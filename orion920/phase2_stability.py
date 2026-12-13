
from __future__ import annotations

import numpy as np
import pandas as pd


# =========================================================
# ORION-920 | PHASE 2.7
# MODEL STABILITY & ROBUSTNESS
# Research only - no live trading signals
# =========================================================

CLASSES = ["DOWN", "FLAT", "UP"]


def _classification_metrics(actual, predicted):
    """Calculate classification metrics for a data group."""

    matrix = np.zeros((3, 3), dtype=int)

    for true_label, pred_label in zip(actual, predicted):

        if true_label in CLASSES and pred_label in CLASSES:

            i = CLASSES.index(true_label)
            j = CLASSES.index(pred_label)

            matrix[i, j] += 1

    total = matrix.sum()

    if total == 0:
        return {}

    recalls = []
    precisions = []
    f1_scores = []

    for i in range(3):

        tp = matrix[i, i]

        actual_count = matrix[i, :].sum()
        predicted_count = matrix[:, i].sum()

        recall = (
            tp / actual_count
            if actual_count else np.nan
        )

        precision = (
            tp / predicted_count
            if predicted_count else 0.0
        )

        if np.isnan(recall):
            continue

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )

        recalls.append(recall)
        precisions.append(precision)
        f1_scores.append(f1)

    return {
        "observations": int(total),

        "accuracy": float(
            np.trace(matrix) / total
        ),

        "balanced_accuracy": (
            float(np.mean(recalls))
            if recalls else np.nan
        ),

        "macro_precision": (
            float(np.mean(precisions))
            if precisions else np.nan
        ),

        "macro_f1": (
            float(np.mean(f1_scores))
            if f1_scores else np.nan
        ),

        "confusion_matrix": matrix.tolist(),
    }


def _prepare_predictions(predictions):
    """Validate and standardize prediction data."""

    if predictions is None or predictions.empty:
        return pd.DataFrame()

    required = [
        "timestamp",
        "outcome",
        "predicted_outcome",
    ]

    missing = [
        col for col in required
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    data = predictions.copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

    if data["timestamp"].dt.tz is None:
        data["timestamp"] = (
            data["timestamp"].dt.tz_localize(
                "Asia/Kolkata"
            )
        )
    else:
        data["timestamp"] = (
            data["timestamp"].dt.tz_convert(
                "Asia/Kolkata"
            )
        )

    data["outcome"] = (
        data["outcome"]
        .astype(str)
        .str.upper()
    )

    data["predicted_outcome"] = (
        data["predicted_outcome"]
        .astype(str)
        .str.upper()
    )

    data = data.dropna(
        subset=["timestamp"]
    )

    data = data[
        data["outcome"].isin(CLASSES)
        & data["predicted_outcome"].isin(CLASSES)
    ].copy()

    data["session_date"] = (
        data["timestamp"].dt.date
    )

    return data


def analyze_daily_stability(predictions):
    """Measure model performance across trading sessions."""

    data = _prepare_predictions(predictions)

    if data.empty:
        return pd.DataFrame()

    group_columns = [
        col for col in [
            "timeframe_minutes",
            "horizon_minutes",
            "session_date",
        ]
        if col in data.columns
    ]

    if "session_date" not in group_columns:
        return pd.DataFrame()

    rows = []

    for key, group in data.groupby(
        group_columns,
        dropna=False
    ):

        if not isinstance(key, tuple):
            key = (key,)

        metrics = _classification_metrics(
            group["outcome"].tolist(),
            group["predicted_outcome"].tolist()
        )

        if not metrics:
            continue

        record = dict(
            zip(group_columns, key)
        )

        record.update({
            name: value
            for name, value in metrics.items()
            if name != "confusion_matrix"
        })

        rows.append(record)

    return pd.DataFrame(rows)


def analyze_fold_stability(fold_details):
    """Measure consistency across validation folds."""

    if (
        fold_details is None
        or fold_details.empty
    ):
        return pd.DataFrame()

    required = [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]

    missing = [
        col for col in required
        if col not in fold_details.columns
    ]

    if missing:
        return pd.DataFrame()

    data = fold_details.copy()

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]

    for col in metric_columns:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    rows = []

    for (timeframe, horizon), group in data.groupby(
        [
            "timeframe_minutes",
            "horizon_minutes",
        ]
    ):

        record = {
            "timeframe_minutes": timeframe,
            "horizon_minutes": horizon,
            "folds": int(group["fold"].nunique()),
        }

        for metric in metric_columns:

            values = group[metric].dropna()

            record[f"{metric}_mean"] = (
                float(values.mean())
                if not values.empty else np.nan
            )

            record[f"{metric}_std"] = (
                float(values.std(ddof=0))
                if not values.empty else np.nan
            )

            record[f"{metric}_minimum"] = (
                float(values.min())
                if not values.empty else np.nan
            )

            record[f"{metric}_maximum"] = (
                float(values.max())
                if not values.empty else np.nan
            )

        balanced = group[
            "balanced_accuracy"
        ].dropna()

        record["folds_above_random_baseline"] = int(
            (balanced > (1 / 3)).sum()
        )

        record["folds_below_random_baseline"] = int(
            (balanced < (1 / 3)).sum()
        )

        rows.append(record)

    return pd.DataFrame(rows)


def analyze_prediction_bias(predictions):
    """Compare actual and predicted class distributions."""

    data = _prepare_predictions(predictions)

    if data.empty:
        return pd.DataFrame()

    group_columns = [
        col for col in [
            "timeframe_minutes",
            "horizon_minutes",
        ]
        if col in data.columns
    ]

    grouped = (
        data.groupby(group_columns)
        if group_columns
        else [(("ALL",), data)]
    )

    rows = []

    for key, group in grouped:

        if not isinstance(key, tuple):
            key = (key,)

        for label in CLASSES:

            actual_count = int(
                (group["outcome"] == label).sum()
            )

            predicted_count = int(
                (
                    group["predicted_outcome"]
                    == label
                ).sum()
            )

            rows.append({
                **dict(zip(group_columns, key)),
                "class": label,
                "actual_count": actual_count,
                "predicted_count": predicted_count,

                "actual_percentage": (
                    actual_count / len(group) * 100
                ),

                "predicted_percentage": (
                    predicted_count / len(group) * 100
                ),

                "prediction_difference": (
                    predicted_count - actual_count
                ),
            })

    return pd.DataFrame(rows)


def summarize_daily_stability(daily_performance):
    """Summarize day-to-day performance variation."""

    if (
        daily_performance is None
        or daily_performance.empty
    ):
        return pd.DataFrame()

    group_columns = [
        col for col in [
            "timeframe_minutes",
            "horizon_minutes",
        ]
        if col in daily_performance.columns
    ]

    rows = []

    for key, group in daily_performance.groupby(
        group_columns
    ):

        if not isinstance(key, tuple):
            key = (key,)

        record = dict(
            zip(group_columns, key)
        )

        record["trading_sessions"] = len(group)

        for metric in [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
        ]:

            values = pd.to_numeric(
                group[metric],
                errors="coerce"
            ).dropna()

            record[f"{metric}_mean"] = (
                float(values.mean())
                if not values.empty else np.nan
            )

            record[f"{metric}_std"] = (
                float(values.std(ddof=0))
                if not values.empty else np.nan
            )

            record[f"{metric}_minimum"] = (
                float(values.min())
                if not values.empty else np.nan
            )

            record[f"{metric}_maximum"] = (
                float(values.max())
                if not values.empty else np.nan
            )

        balanced = group[
            "balanced_accuracy"
        ].dropna()

        record["sessions_above_random_baseline"] = int(
            (balanced > (1 / 3)).sum()
        )

        rows.append(record)

    return pd.DataFrame(rows)


def run_stability_analysis(
    predictions,
    fold_details=None,
):
    """
    Complete Phase 2.7 stability analysis.

    No model fitting.
    No future data leakage.
    No live trading signals.
    """

    data = _prepare_predictions(predictions)

    if data.empty:
        return {
            "status": "No valid predictions available.",
            "daily_performance": pd.DataFrame(),
            "daily_summary": pd.DataFrame(),
            "fold_stability": pd.DataFrame(),
            "prediction_bias": pd.DataFrame(),
        }

    daily_performance = analyze_daily_stability(
        data
    )

    daily_summary = summarize_daily_stability(
        daily_performance
    )

    fold_stability = analyze_fold_stability(
        fold_details
    )

    prediction_bias = analyze_prediction_bias(
        data
    )

    return {
        "status": "Stability analysis completed.",

        "daily_performance": daily_performance,

        "daily_summary": daily_summary,

        "fold_stability": fold_stability,

        "prediction_bias": prediction_bias,
  }
          

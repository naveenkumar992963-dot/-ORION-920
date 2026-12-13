
from __future__ import annotations

import numpy as np
import pandas as pd


CLASSES = ["DOWN", "FLAT", "UP"]

MODELS = ["BASELINE", "CLASS_WEIGHTED"]


def _empty_result(status):
    return {
        "status": status,
        "fold_performance": pd.DataFrame(),
        "temporal_analysis": pd.DataFrame(),
        "class_performance": pd.DataFrame(),
        "robustness_summary": pd.DataFrame(),
    }


def _calculate_metrics(actual, predicted):
    matrix = np.zeros((3, 3), dtype=int)

    for true_label, pred_label in zip(actual, predicted):
        matrix[
            CLASSES.index(true_label),
            CLASSES.index(pred_label)
        ] += 1

    total = int(matrix.sum())

    if total == 0:
        return None

    recalls = []
    precisions = []
    f1_scores = []

    for i in range(3):

        tp = matrix[i, i]
        actual_count = matrix[i, :].sum()
        predicted_count = matrix[:, i].sum()

        recall = (
            tp / actual_count
            if actual_count > 0
            else np.nan
        )

        precision = (
            tp / predicted_count
            if predicted_count > 0
            else 0.0
        )

        if not np.isnan(recall):
            recalls.append(recall)

        if not np.isnan(recall) and (
            precision + recall > 0
        ):
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )
        else:
            f1 = 0.0

        precisions.append(precision)
        f1_scores.append(f1)

    return {
        "observations": total,
        "accuracy": float(
            np.trace(matrix) / total
        ),
        "balanced_accuracy": (
            float(np.mean(recalls))
            if recalls else np.nan
        ),
        "macro_precision": float(
            np.mean(precisions)
        ),
        "macro_f1": float(
            np.mean(f1_scores)
        ),
        "confusion_matrix": matrix.tolist(),
    }


def _prepare_predictions(improvement_result):

    if not isinstance(improvement_result, dict):
        return None, "Invalid improvement result."

    predictions = improvement_result.get(
        "predictions"
    )

    if (
        predictions is None
        or not isinstance(predictions, pd.DataFrame)
        or predictions.empty
    ):
        return None, "No prediction data available."

    required = [
        "timestamp",
        "outcome",
        "predicted_outcome",
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "fold",
    ]

    missing = [
        col for col in required
        if col not in predictions.columns
    ]

    if missing:
        return None, (
            f"Missing prediction columns: {missing}"
        )

    data = predictions.copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce",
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

    data = data.dropna(
        subset=[
            "timestamp",
            "outcome",
            "predicted_outcome",
            "timeframe_minutes",
            "horizon_minutes",
            "fold",
        ]
    )

    data["model"] = (
        data["model"].astype(str).str.strip()
    )

    data = data[
        data["model"].isin(MODELS)
        & data["outcome"].isin(CLASSES)
        & data["predicted_outcome"].isin(CLASSES)
    ].copy()

    if data.empty:
        return None, "No valid prediction rows."

    data["session_date"] = (
        data["timestamp"].dt.date
    )

    return data, None


def _analyze_fold_performance(data):

    rows = []

    group_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "fold",
    ]

    for keys, group in data.groupby(group_columns):

        metrics = _calculate_metrics(
            group["outcome"].tolist(),
            group["predicted_outcome"].tolist(),
        )

        if metrics is None:
            continue

        rows.append({
            "timeframe_minutes": keys[0],
            "horizon_minutes": keys[1],
            "model": keys[2],
            "fold": keys[3],
            "start_date": group["session_date"].min(),
            "end_date": group["session_date"].max(),
            "observations": metrics["observations"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics[
                "balanced_accuracy"
            ],
            "macro_precision": metrics[
                "macro_precision"
            ],
            "macro_f1": metrics["macro_f1"],
        })

    return pd.DataFrame(rows)


def _analyze_temporal_generalization(fold_performance):

    rows = []

    if fold_performance.empty:
        return pd.DataFrame()

    group_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
    ]

    for keys, group in fold_performance.groupby(
        group_columns
    ):

        group = group.sort_values("fold").reset_index(
            drop=True
        )

        if len(group) < 2:
            continue

        split = max(1, len(group) // 2)

        early = group.iloc[:split]
        later = group.iloc[split:]

        if later.empty:
            continue

        early_accuracy = early["accuracy"].mean()
        later_accuracy = later["accuracy"].mean()

        early_balanced = (
            early["balanced_accuracy"].mean()
        )

        later_balanced = (
            later["balanced_accuracy"].mean()
        )

        rows.append({
            "timeframe_minutes": keys[0],
            "horizon_minutes": keys[1],
            "model": keys[2],
            "early_fold_count": len(early),
            "later_fold_count": len(later),
            "early_accuracy": early_accuracy,
            "later_accuracy": later_accuracy,
            "accuracy_change": (
                later_accuracy - early_accuracy
            ),
            "early_balanced_accuracy": early_balanced,
            "later_balanced_accuracy": later_balanced,
            "balanced_accuracy_change": (
                later_balanced - early_balanced
            ),
        })

    return pd.DataFrame(rows)


def _analyze_class_performance(data):

    rows = []

    group_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
    ]

    for keys, group in data.groupby(group_columns):

        actual = group["outcome"].tolist()
        predicted = group["predicted_outcome"].tolist()

        for label in CLASSES:

            true_positive = sum(
                1 for a, p in zip(actual, predicted)
                if a == label and p == label
            )

            actual_count = sum(
                1 for a in actual if a == label
            )

            predicted_count = sum(
                1 for p in predicted if p == label
            )

            recall = (
                true_positive / actual_count
                if actual_count else np.nan
            )

            precision = (
                true_positive / predicted_count
                if predicted_count else 0.0
            )

            if (
                not np.isnan(recall)
                and precision + recall > 0
            ):
                f1 = (
                    2 * precision * recall
                    / (precision + recall)
                )
            else:
                f1 = 0.0

            rows.append({
                "timeframe_minutes": keys[0],
                "horizon_minutes": keys[1],
                "model": keys[2],
                "class": label,
                "actual_count": actual_count,
                "predicted_count": predicted_count,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            })

    return pd.DataFrame(rows)


def _build_robustness_summary(
    fold_performance,
    temporal_analysis,
):

    rows = []

    if fold_performance.empty:
        return pd.DataFrame()

    group_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
    ]

    for keys, group in fold_performance.groupby(
        group_columns
    ):

        accuracy = group["accuracy"]
        balanced = group["balanced_accuracy"]
        macro_f1 = group["macro_f1"]

        temporal_match = temporal_analysis[
            (
                temporal_analysis["timeframe_minutes"]
                == keys[0]
            )
            & (
                temporal_analysis["horizon_minutes"]
                == keys[1]
            )
            & (
                temporal_analysis["model"]
                == keys[2]
            )
        ]

        if not temporal_match.empty:
            temporal_change = temporal_match.iloc[0][
                "balanced_accuracy_change"
            ]
        else:
            temporal_change = np.nan

        rows.append({
            "timeframe_minutes": keys[0],
            "horizon_minutes": keys[1],
            "model": keys[2],
            "fold_count": group["fold"].nunique(),
            "total_observations": int(
                group["observations"].sum()
            ),
            "accuracy_mean": accuracy.mean(),
            "accuracy_std": accuracy.std(ddof=0),
            "balanced_accuracy_mean": balanced.mean(),
            "balanced_accuracy_std": balanced.std(
                ddof=0
            ),
            "macro_f1_mean": macro_f1.mean(),
            "macro_f1_std": macro_f1.std(ddof=0),
            "positive_balanced_accuracy_folds": int(
                (balanced > 0.50).sum()
            ),
            "temporal_balanced_accuracy_change": (
                temporal_change
            ),
            "robustness_status": (
                "LIMITED EVIDENCE"
                if len(group) < 5
                else "RESEARCH EVIDENCE AVAILABLE"
            ),
        })

    return pd.DataFrame(rows)


def analyze_robustness(improvement_result):
    """
    Phase 2.9:
    Fold consistency and temporal generalization analysis.

    Research only. Does not generate trading signals.
    """

    data, error = _prepare_predictions(
        improvement_result
    )

    if error:
        return _empty_result(error)

    fold_performance = _analyze_fold_performance(
        data
    )

    temporal_analysis = (
        _analyze_temporal_generalization(
            fold_performance
        )
    )

    class_performance = _analyze_class_performance(
        data
    )

    robustness_summary = _build_robustness_summary(
        fold_performance,
        temporal_analysis,
    )

    if fold_performance.empty:
        return _empty_result(
            "No valid fold performance could be calculated."
        )

    return {
        "status": (
            "Phase 2.9 robustness analysis completed."
        ),
        "fold_performance": fold_performance,
        "temporal_analysis": temporal_analysis,
        "class_performance": class_performance,
        "robustness_summary": robustness_summary,
  }
  

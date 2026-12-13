
from __future__ import annotations

import numpy as np
import pandas as pd

from orion920.phase2_signal_research import (
    build_feature_outcome_dataset,
    TIMEFRAMES,
    HORIZONS,
)


# =========================================================
# ORION-920 | PHASE 2.5
# WALK-FORWARD VALIDATION
# Research only - no live trading signals
# =========================================================

CLASSES = ["DOWN", "FLAT", "UP"]

VALIDATION_FEATURES = [
    "return_1m",
    "return_3m",
    "return_5m",
    "realized_vol_5",
    "realized_vol_15",
    "vwap_deviation",
    "volume_z20",
]


def _softmax(logits):
    logits = logits - np.max(
        logits,
        axis=1,
        keepdims=True
    )

    exp_values = np.exp(logits)

    return exp_values / np.sum(
        exp_values,
        axis=1,
        keepdims=True
    )


def _prepare_matrix(train, test, features):
    """Fit preprocessing on training data only."""

    train_x = train[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    test_x = test[features].apply(
        pd.to_numeric,
        errors="coerce"
    )

    medians = train_x.median()

    usable = medians[
        medians.notna()
    ].index.tolist()

    if not usable:
        return None, None

    train_x = train_x[usable].fillna(
        medians[usable]
    )

    test_x = test_x[usable].fillna(
        medians[usable]
    )

    means = train_x.mean()
    stds = train_x.std().replace(
        0, 1
    ).fillna(1)

    train_x = (
        train_x - means
    ) / stds

    test_x = (
        test_x - means
    ) / stds

    train_x = train_x.replace(
        [np.inf, -np.inf],
        0
    ).fillna(0)

    test_x = test_x.replace(
        [np.inf, -np.inf],
        0
    ).fillna(0)

    return (
        train_x.to_numpy(dtype=float),
        test_x.to_numpy(dtype=float)
    )


def _fit_logistic_regression(
    x,
    y,
    learning_rate=0.1,
    iterations=500,
    l2=0.01
):
    """Multiclass softmax logistic regression."""

    class_to_id = {
        label: index
        for index, label in enumerate(CLASSES)
    }

    y_encoded = np.array([
        class_to_id[label]
        for label in y
    ])

    x = np.column_stack([
        np.ones(len(x)),
        x
    ])

    targets = np.eye(
        len(CLASSES)
    )[y_encoded]

    weights = np.zeros(
        (x.shape[1], len(CLASSES))
    )

    for _ in range(iterations):

        probabilities = _softmax(
            x @ weights
        )

        gradient = (
            x.T
            @ (probabilities - targets)
        ) / len(x)

        gradient[1:] += (
            l2 * weights[1:]
        )

        weights -= (
            learning_rate * gradient
        )

    return weights


def _predict_probabilities(weights, x):
    x = np.column_stack([
        np.ones(len(x)),
        x
    ])

    return _softmax(
        x @ weights
    )


def _calculate_metrics(actual, predicted):
    """Calculate multiclass classification metrics."""

    matrix = np.zeros(
        (len(CLASSES), len(CLASSES)),
        dtype=int
    )

    class_to_id = {
        label: index
        for index, label in enumerate(CLASSES)
    }

    for true_label, predicted_label in zip(
        actual, predicted
    ):

        matrix[
            class_to_id[true_label],
            class_to_id[predicted_label]
        ] += 1

    total = matrix.sum()

    accuracy = (
        np.trace(matrix) / total
        if total else np.nan
    )

    recalls = []
    precisions = []
    f1_scores = []

    for index in range(len(CLASSES)):

        true_positive = matrix[index, index]

        actual_count = matrix[index, :].sum()
        predicted_count = matrix[:, index].sum()

        recall = (
            true_positive / actual_count
            if actual_count else np.nan
        )

        precision = (
            true_positive / predicted_count
            if predicted_count else 0.0
        )

        if np.isnan(recall):
            f1 = np.nan
        elif precision + recall == 0:
            f1 = 0.0
        else:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )

        if not np.isnan(recall):
            recalls.append(recall)

        precisions.append(precision)

        if not np.isnan(f1):
            f1_scores.append(f1)

    return {
        "observations": int(total),
        "accuracy": accuracy,
        "balanced_accuracy": (
            float(np.mean(recalls))
            if recalls else np.nan
        ),
        "macro_precision": float(
            np.mean(precisions)
        ),
        "macro_recall": (
            float(np.mean(recalls))
            if recalls else np.nan
        ),
        "macro_f1": (
            float(np.mean(f1_scores))
            if f1_scores else np.nan
        ),
        "confusion_matrix": matrix.tolist(),
    }


def run_walk_forward_validation(
    feature_frames,
    outcomes,
    min_train_sessions=10,
    test_sessions=3,
):
    """
    Chronological walk-forward validation.

    Each fold trains only on earlier sessions
    and tests on later unseen sessions.

    No random shuffling is used.
    """

    dataset = build_feature_outcome_dataset(
        feature_frames,
        outcomes
    )

    if dataset.empty:
        return {
            "summary": pd.DataFrame(),
            "fold_details": pd.DataFrame(),
            "predictions": pd.DataFrame(),
            "status": "No matched feature/outcome data."
        }

    dataset = dataset.copy()

    dataset["timestamp"] = pd.to_datetime(
        dataset["timestamp"],
        errors="coerce"
    )

    if dataset["timestamp"].dt.tz is None:
        dataset["timestamp"] = (
            dataset["timestamp"].dt.tz_localize(
                "Asia/Kolkata"
            )
        )
    else:
        dataset["timestamp"] = (
            dataset["timestamp"].dt.tz_convert(
                "Asia/Kolkata"
            )
        )

    dataset = dataset.dropna(
        subset=["timestamp", "outcome"]
    )

    dataset["session_date"] = (
        dataset["timestamp"].dt.date
    )

    available_features = [
        feature
        for feature in VALIDATION_FEATURES
        if feature in dataset.columns
    ]

    if not available_features:
        return {
            "summary": pd.DataFrame(),
            "fold_details": pd.DataFrame(),
            "predictions": pd.DataFrame(),
            "status": "No supported validation features."
        }

    all_predictions = []
    fold_results = []

    for timeframe in TIMEFRAMES:

        for horizon in HORIZONS:

            subset = dataset[
                (
                    dataset["timeframe_minutes"]
                    == timeframe
                )
                & (
                    dataset["horizon_minutes"]
                    == horizon
                )
            ].copy()

            subset = subset[
                subset["outcome"].isin(CLASSES)
            ]

            if subset.empty:
                continue

            dates = sorted(
                subset["session_date"].unique()
            )

            if len(dates) <= min_train_sessions:
                continue

            fold_number = 0

            for start in range(
                min_train_sessions,
                len(dates),
                test_sessions
            ):

                train_dates = dates[:start]

                test_dates = dates[
                    start:start + test_sessions
                ]

                if not test_dates:
                    continue

                train = subset[
                    subset["session_date"].isin(
                        train_dates
                    )
                ].copy()

                test = subset[
                    subset["session_date"].isin(
                        test_dates
                    )
                ].copy()

                if train.empty or test.empty:
                    continue

                if train["outcome"].nunique() < 2:
                    continue

                x_train, x_test = _prepare_matrix(
                    train,
                    test,
                    available_features
                )

                if x_train is None or x_test is None:
                    continue

                weights = _fit_logistic_regression(
                    x_train,
                    train["outcome"].tolist()
                )

                probabilities = (
                    _predict_probabilities(
                        weights,
                        x_test
                    )
                )

                predicted_indices = (
                    np.argmax(
                        probabilities,
                        axis=1
                    )
                )

                predicted_labels = [
                    CLASSES[index]
                    for index in predicted_indices
                ]

                actual_labels = (
                    test["outcome"].tolist()
                )

                metrics = _calculate_metrics(
                    actual_labels,
                    predicted_labels
                )

                fold_number += 1

                fold_results.append({
                    "timeframe_minutes": timeframe,
                    "horizon_minutes": horizon,
                    "fold": fold_number,
                    "train_sessions": len(train_dates),
                    "test_sessions": len(test_dates),
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics[
                        "balanced_accuracy"
                    ],
                    "macro_precision": metrics[
                        "macro_precision"
                    ],
                    "macro_recall": metrics[
                        "macro_recall"
                    ],
                    "macro_f1": metrics["macro_f1"],
                    "confusion_matrix": metrics[
                        "confusion_matrix"
                    ],
                })

                fold_predictions = test[
                    [
                        "timestamp",
                        "outcome",
                        "future_points",
                    ]
                ].copy()

                fold_predictions["timeframe_minutes"] = (
                    timeframe
                )

                fold_predictions["horizon_minutes"] = (
                    horizon
                )

                fold_predictions["fold"] = fold_number

                fold_predictions["predicted_outcome"] = (
                    predicted_labels
                )

                fold_predictions["correct"] = (
                    fold_predictions["outcome"]
                    == fold_predictions["predicted_outcome"]
                )

                for index, label in enumerate(CLASSES):
                    fold_predictions[
                        f"probability_{label.lower()}"
                    ] = probabilities[:, index]

                all_predictions.append(
                    fold_predictions
                )

    predictions = (
        pd.concat(
            all_predictions,
            ignore_index=True
        )
        if all_predictions
        else pd.DataFrame()
    )

    fold_details = pd.DataFrame(
        fold_results
    )

    summary_rows = []

    if not predictions.empty:

        for (timeframe, horizon), group in predictions.groupby(
            [
                "timeframe_minutes",
                "horizon_minutes",
            ]
        ):

            metrics = _calculate_metrics(
                group["outcome"].tolist(),
                group["predicted_outcome"].tolist()
            )

            summary_rows.append({
                "timeframe_minutes": timeframe,
                "horizon_minutes": horizon,
                "observations": metrics["observations"],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics[
                    "balanced_accuracy"
                ],
                "macro_precision": metrics[
                    "macro_precision"
                ],
                "macro_recall": metrics[
                    "macro_recall"
                ],
                "macro_f1": metrics["macro_f1"],
                "confusion_matrix": metrics[
                    "confusion_matrix"
                ],
                "folds": int(group["fold"].nunique()),
            })

    summary = pd.DataFrame(
        summary_rows
    )

    status = (
        "Walk-forward validation completed."
        if not summary.empty
        else (
            "Insufficient historical sessions "
            "for walk-forward validation."
        )
    )

    return {
        "summary": summary,
        "fold_details": fold_details,
        "predictions": predictions,
        "status": status,
  }
  

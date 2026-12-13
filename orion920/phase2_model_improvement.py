
from __future__ import annotations

import numpy as np
import pandas as pd

from orion920.phase2_signal_research import (
    build_feature_outcome_dataset,
    TIMEFRAMES,
    HORIZONS,
)

CLASSES = ["DOWN", "FLAT", "UP"]

FEATURES = [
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
        logits, axis=1, keepdims=True
    )
    exp_values = np.exp(logits)

    return exp_values / exp_values.sum(
        axis=1, keepdims=True
    )


def _prepare_data(train, test, features):
    train_x = train[features].apply(
        pd.to_numeric, errors="coerce"
    )
    test_x = test[features].apply(
        pd.to_numeric, errors="coerce"
    )

    medians = train_x.median()
    usable = medians[medians.notna()].index.tolist()

    if not usable:
        return None, None

    train_x = train_x[usable].fillna(medians[usable])
    test_x = test_x[usable].fillna(medians[usable])

    means = train_x.mean()
    stds = train_x.std().replace(0, 1).fillna(1)

    train_x = ((train_x - means) / stds).replace(
        [np.inf, -np.inf], 0
    ).fillna(0)

    test_x = ((test_x - means) / stds).replace(
        [np.inf, -np.inf], 0
    ).fillna(0)

    return (
        train_x.to_numpy(dtype=float),
        test_x.to_numpy(dtype=float),
    )


def _class_weights(labels):
    counts = pd.Series(labels).value_counts()

    weights = {}

    for label in CLASSES:
        count = counts.get(label, 0)

        if count:
            weights[label] = min(
                5.0,
                np.sqrt(len(labels) / (3 * count))
            )
        else:
            weights[label] = 0.0

    present = [
        weights[label]
        for label in CLASSES
        if weights[label] > 0
    ]

    average = np.mean(present) if present else 1.0

    return {
        label: value / average
        for label, value in weights.items()
    }


def _fit_model(
    x,
    labels,
    weighted=False,
    iterations=600,
    learning_rate=0.05,
    l2=0.02,
):
    class_ids = {
        label: index
        for index, label in enumerate(CLASSES)
    }

    y = np.array([
        class_ids[label] for label in labels
    ])

    x = np.column_stack([np.ones(len(x)), x])
    targets = np.eye(3)[y]

    sample_weights = np.ones(len(y))

    if weighted:
        weights = _class_weights(labels)

        sample_weights = np.array([
            weights[label] for label in labels
        ])

    model_weights = np.zeros((x.shape[1], 3))

    for _ in range(iterations):
        probabilities = _softmax(x @ model_weights)

        errors = (
            probabilities - targets
        ) * sample_weights[:, None]

        gradient = (
            x.T @ errors
        ) / sample_weights.sum()

        gradient[1:] += l2 * model_weights[1:]

        model_weights -= learning_rate * gradient

    return model_weights


def _predict(model_weights, x):
    x = np.column_stack([np.ones(len(x)), x])

    probabilities = _softmax(x @ model_weights)

    indices = np.argmax(probabilities, axis=1)

    labels = [CLASSES[i] for i in indices]

    return labels, probabilities


def _metrics(actual, predicted):
    matrix = np.zeros((3, 3), dtype=int)

    for true_label, pred_label in zip(actual, predicted):
        matrix[
            CLASSES.index(true_label),
            CLASSES.index(pred_label)
        ] += 1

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

        f1 = (
            2 * precision * recall / (precision + recall)
            if not np.isnan(recall)
            and precision + recall > 0
            else 0.0
        )

        if not np.isnan(recall):
            recalls.append(recall)

        precisions.append(precision)
        f1_scores.append(f1)

    total = matrix.sum()

    return {
        "observations": int(total),
        "accuracy": (
            float(np.trace(matrix) / total)
            if total else np.nan
        ),
        "balanced_accuracy": (
            float(np.mean(recalls))
            if recalls else np.nan
        ),
        "macro_precision": float(np.mean(precisions)),
        "macro_f1": float(np.mean(f1_scores)),
        "confusion_matrix": matrix.tolist(),
    }


def run_model_improvement(
    feature_frames,
    outcomes,
    min_train_sessions=10,
    test_sessions=3,
):
    dataset = build_feature_outcome_dataset(
        feature_frames, outcomes
    )

    empty = {
        "summary": pd.DataFrame(),
        "fold_details": pd.DataFrame(),
        "predictions": pd.DataFrame(),
        "status": "Insufficient matched historical data.",
    }

    if dataset.empty:
        return empty

    dataset = dataset.copy()

    dataset["timestamp"] = pd.to_datetime(
        dataset["timestamp"], errors="coerce"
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

    dataset = dataset[
        dataset["outcome"].isin(CLASSES)
    ].copy()

    if dataset.empty:
        return empty

    dataset["session_date"] = (
        dataset["timestamp"].dt.date
    )

    available_features = [
        feature for feature in FEATURES
        if feature in dataset.columns
    ]

    if not available_features:
        empty["status"] = "No usable model features."
        return empty

    prediction_rows = []
    fold_rows = []

    for timeframe in TIMEFRAMES:
        for horizon in HORIZONS:

            subset = dataset[
                (dataset["timeframe_minutes"] == timeframe)
                & (dataset["horizon_minutes"] == horizon)
            ].copy()

            dates = sorted(
                subset["session_date"].unique()
            )

            if len(dates) <= min_train_sessions:
                continue

            fold = 0

            for start in range(
                min_train_sessions,
                len(dates),
                test_sessions,
            ):
                train_dates = dates[:start]

                test_dates = dates[
                    start:start + test_sessions
                ]

                if not test_dates:
                    continue

                train = subset[
                    subset["session_date"].isin(train_dates)
                ].copy()

                test = subset[
                    subset["session_date"].isin(test_dates)
                ].copy()

                if train.empty or test.empty:
                    continue

                if train["outcome"].nunique() < 2:
                    continue

                x_train, x_test = _prepare_data(
                    train,
                    test,
                    available_features,
                )

                if x_train is None:
                    continue

                actual = test["outcome"].tolist()

                # One fold number for both models
                fold += 1

                for model_name, weighted in [
                    ("BASELINE", False),
                    ("CLASS_WEIGHTED", True),
                ]:
                    fitted = _fit_model(
                        x_train,
                        train["outcome"].tolist(),
                        weighted=weighted,
                    )

                    predicted, probabilities = _predict(
                        fitted,
                        x_test,
                    )

                    result_metrics = _metrics(
                        actual,
                        predicted,
                    )

                    fold_rows.append({
                        "timeframe_minutes": timeframe,
                        "horizon_minutes": horizon,
                        "model": model_name,
                        "fold": fold,
                        "train_sessions": len(train_dates),
                        "test_sessions": len(test_dates),
                        "train_samples": len(train),
                        "test_samples": len(test),
                        "observations": result_metrics[
                            "observations"
                        ],
                        "accuracy": result_metrics["accuracy"],
                        "balanced_accuracy": result_metrics[
                            "balanced_accuracy"
                        ],
                        "macro_f1": result_metrics["macro_f1"],
                        "confusion_matrix": result_metrics[
                            "confusion_matrix"
                        ],
                    })

                    frame = test[
                        ["timestamp", "outcome"]
                    ].copy()

                    frame["timeframe_minutes"] = timeframe
                    frame["horizon_minutes"] = horizon
                    frame["model"] = model_name
                    frame["fold"] = fold
                    frame["predicted_outcome"] = predicted

                    for i, label in enumerate(CLASSES):
                        frame[
                            f"probability_{label.lower()}"
                        ] = probabilities[:, i]

                    prediction_rows.append(frame)

    predictions = (
        pd.concat(prediction_rows, ignore_index=True)
        if prediction_rows else pd.DataFrame()
    )

    fold_details = pd.DataFrame(fold_rows)

    if predictions.empty:
        empty["status"] = (
            "No validation folds could be generated."
        )
        return empty

    summary_rows = []

    for keys, group in predictions.groupby(
        ["timeframe_minutes", "horizon_minutes", "model"]
    ):
        metrics = _metrics(
            group["outcome"].tolist(),
            group["predicted_outcome"].tolist(),
        )

        summary_rows.append({
            "timeframe_minutes": keys[0],
            "horizon_minutes": keys[1],
            "model": keys[2],
            "observations": metrics["observations"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_f1": metrics["macro_f1"],
            "confusion_matrix": metrics["confusion_matrix"],
        })

    return {
        "summary": pd.DataFrame(summary_rows),
        "fold_details": fold_details,
        "predictions": predictions,
        "status": "Model comparison completed.",
    }
    

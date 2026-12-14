
import numpy as np
import pandas as pd

from phase2_signal_research import (
    build_feature_outcome_dataset,
    TIMEFRAMES,
    HORIZONS,
)


CLASSES = ["DOWN", "FLAT", "UP"]

VALIDATION_FEATURES = [
    "return_1m",
    "return_3m",
    "return_5m",
    "momentum_5",
    "momentum_15",
    "realized_vol_5",
    "realized_vol_15",
    "vwap_deviation",
    "volume_z20",
]


def _softmax(values):
    values = values - np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(np.clip(values, -50, 50))
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def _prepare_matrix(train_df, test_df):
    available_features = [
        col for col in VALIDATION_FEATURES
        if col in train_df.columns and col in test_df.columns
    ]

    usable_features = []

    for col in available_features:
        train_values = pd.to_numeric(
            train_df[col], errors="coerce"
        )

        if train_values.notna().any():
            usable_features.append(col)

    if not usable_features:
        raise ValueError("No usable training features available.")

    train_x = train_df[usable_features].apply(
        pd.to_numeric, errors="coerce"
    )
    test_x = test_df[usable_features].apply(
        pd.to_numeric, errors="coerce"
    )

    medians = train_x.median().fillna(0)

    train_x = train_x.fillna(medians)
    test_x = test_x.fillna(medians)

    means = train_x.mean()
    stds = train_x.std(ddof=0).replace(0, 1).fillna(1)

    train_x = (train_x - means) / stds
    test_x = (test_x - means) / stds

    train_x = train_x.replace(
        [np.inf, -np.inf], 0
    ).fillna(0)

    test_x = test_x.replace(
        [np.inf, -np.inf], 0
    ).fillna(0)

    return (
        train_x.to_numpy(dtype=float),
        test_x.to_numpy(dtype=float),
        usable_features,
    )


def _fit_logistic_regression(
    X,
    y,
    learning_rate=0.05,
    epochs=700,
    regularization=0.01,
):
    class_to_index = {
        label: index for index, label in enumerate(CLASSES)
    }

    y_encoded = np.array([
        class_to_index[label] for label in y
    ])

    n_samples, n_features = X.shape

    weights = np.zeros((n_features, len(CLASSES)))
    bias = np.zeros(len(CLASSES))

    for _ in range(epochs):
        scores = X @ weights + bias
        probabilities = _softmax(scores)

        targets = np.zeros_like(probabilities)
        targets[np.arange(n_samples), y_encoded] = 1

        errors = probabilities - targets

        grad_weights = (
            X.T @ errors
        ) / n_samples + regularization * weights

        grad_bias = np.mean(errors, axis=0)

        weights -= learning_rate * grad_weights
        bias -= learning_rate * grad_bias

    return weights, bias


def _predict_probabilities(X, weights, bias):
    return _softmax(X @ weights + bias)


def _calculate_metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    accuracy = float(np.mean(actual == predicted))

    recalls = []
    precisions = []
    f1_scores = []

    class_counts = {}

    for label in CLASSES:
        true_positive = np.sum(
            (actual == label) & (predicted == label)
        )
        false_positive = np.sum(
            (actual != label) & (predicted == label)
        )
        false_negative = np.sum(
            (actual == label) & (predicted != label)
        )

        support = int(np.sum(actual == label))
        class_counts[label] = support

        recall = (
            true_positive / support if support > 0 else np.nan
        )

        precision_denominator = (
            true_positive + false_positive
        )

        precision = (
            true_positive / precision_denominator
            if precision_denominator > 0
            else 0.0
        )

        if np.isnan(recall):
            f1 = np.nan
        elif precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        recalls.append(recall)
        precisions.append(precision)
        f1_scores.append(f1)

    valid_recalls = [
        value for value in recalls if not np.isnan(value)
    ]

    valid_f1 = [
        value for value in f1_scores if not np.isnan(value)
    ]

    balanced_accuracy = (
        float(np.mean(valid_recalls))
        if valid_recalls else 0.0
    )

    macro_f1 = (
        float(np.mean(valid_f1))
        if valid_f1 else 0.0
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "class_counts": class_counts,
    }


def run_walk_forward_validation(
    feature_frames,
    outcomes,
    min_train_sessions=10,
    test_sessions=3,
):
    all_predictions = []
    fold_details = []

    for timeframe in TIMEFRAMES:
        if timeframe not in feature_frames:
            continue

        dataset = build_feature_outcome_dataset(
            feature_frames[timeframe],
            outcomes,
            timeframe,
        )

        if dataset is None or dataset.empty:
            continue

        required_columns = [
            "timestamp",
            "feature_available_at",
            "outcome",
            "horizon_minutes",
            "timeframe_minutes",
        ]

        if not all(
            col in dataset.columns for col in required_columns
        ):
            continue

        dataset = dataset.copy()

        dataset["timestamp"] = pd.to_datetime(
            dataset["timestamp"], errors="coerce"
        )

        dataset["feature_available_at"] = pd.to_datetime(
            dataset["feature_available_at"], errors="coerce"
        )

        dataset = dataset.dropna(
            subset=[
                "timestamp",
                "feature_available_at",
                "outcome",
            ]
        )

        # A feature cannot be used before its candle is complete.
        dataset = dataset[
            dataset["feature_available_at"] > dataset["timestamp"]
        ].copy()

        dataset = dataset[
            dataset["outcome"].isin(CLASSES)
        ].copy()

        if dataset.empty:
            continue

        dataset["session_date"] = (
            dataset["feature_available_at"].dt.date
        )

        session_dates = sorted(
            dataset["session_date"].unique()
        )

        if len(session_dates) <= min_train_sessions:
            continue

        fold_number = 0

        for test_start in range(
            min_train_sessions,
            len(session_dates),
            test_sessions,
        ):
            train_dates = session_dates[:test_start]

            test_dates = session_dates[
                test_start:test_start + test_sessions
            ]

            if not test_dates:
                continue

            train_df = dataset[
                dataset["session_date"].isin(train_dates)
            ].copy()

            test_df = dataset[
                dataset["session_date"].isin(test_dates)
            ].copy()

            if train_df.empty or test_df.empty:
                continue

            if train_df["outcome"].nunique() < 2:
                continue

            try:
                X_train, X_test, used_features = _prepare_matrix(
                    train_df, test_df
                )

                weights, bias = _fit_logistic_regression(
                    X_train,
                    train_df["outcome"].tolist(),
                )

                probabilities = _predict_probabilities(
                    X_test,
                    weights,
                    bias,
                )

            except Exception:
                continue

            predicted_indices = np.argmax(
                probabilities, axis=1
            )

            predicted_labels = [
                CLASSES[index] for index in predicted_indices
            ]

            actual_labels = test_df["outcome"].tolist()

            metrics = _calculate_metrics(
                actual_labels,
                predicted_labels,
            )

            fold_number += 1

            fold_details.append({
                "timeframe_minutes": timeframe,
                "fold": fold_number,
                "train_sessions": len(train_dates),
                "test_sessions": len(test_dates),
                "train_samples": len(train_df),
                "test_samples": len(test_df),
                "observations": len(test_df),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "class_counts": str(metrics["class_counts"]),
                "features_used": ", ".join(used_features),
            })

            for index, (_, row) in enumerate(
                test_df.iterrows()
            ):
                all_predictions.append({
                    "timestamp": row["timestamp"],
                    "feature_available_at": row[
                        "feature_available_at"
                    ],
                    "prediction_time": row[
                        "feature_available_at"
                    ],
                    "outcome": row["outcome"],
                    "future_points": row.get(
                        "future_points", np.nan
                    ),
                    "timeframe_minutes": timeframe,
                    "horizon_minutes": row[
                        "horizon_minutes"
                    ],
                    "fold": fold_number,
                    "predicted_outcome": predicted_labels[index],
                    "probability_down": float(
                        probabilities[index, 0]
                    ),
                    "probability_flat": float(
                        probabilities[index, 1]
                    ),
                    "probability_up": float(
                        probabilities[index, 2]
                    ),
                    "probabilities": probabilities[
                        index
                    ].tolist(),
                })

    predictions = pd.DataFrame(all_predictions)
    folds = pd.DataFrame(fold_details)

    if predictions.empty:
        summary = pd.DataFrame()
    else:
        summary_rows = []

        for (timeframe, horizon), group in predictions.groupby(
            ["timeframe_minutes", "horizon_minutes"]
        ):
            metrics = _calculate_metrics(
                group["outcome"].tolist(),
                group["predicted_outcome"].tolist(),
            )

            summary_rows.append({
                "timeframe_minutes": timeframe,
                "horizon_minutes": horizon,
                "samples": len(group),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics[
                    "balanced_accuracy"
                ],
                "macro_f1": metrics["macro_f1"],
            })

        summary = pd.DataFrame(summary_rows)

    return {
        "summary": summary,
        "fold_details": folds,
        "predictions": predictions,
        "status": (
            "VALIDATION COMPLETED"
            if not predictions.empty
            else "INSUFFICIENT VALIDATION DATA"
        ),
    }
    

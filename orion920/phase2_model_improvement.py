
import numpy as np
import pandas as pd

from .phase2_signal_research import (
    build_feature_outcome_dataset,
    TIMEFRAMES,
    HORIZONS,
)


CLASSES = ["DOWN", "FLAT", "UP"]

MODEL_FEATURES = [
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
    features = [
        col for col in MODEL_FEATURES
        if col in train_df.columns and col in test_df.columns
    ]

    usable_features = []

    for col in features:
        values = pd.to_numeric(train_df[col], errors="coerce")
        if values.notna().any():
            usable_features.append(col)

    if not usable_features:
        raise ValueError("No usable features found.")

    train_x = train_df[usable_features].apply(
        pd.to_numeric, errors="coerce"
    )
    test_x = test_df[usable_features].apply(
        pd.to_numeric, errors="coerce"
    )

    # Fit imputation and scaling on training data only.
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


def _class_weights(y):
    counts = pd.Series(y).value_counts()
    total = len(y)
    weights = {}

    for label in CLASSES:
        count = int(counts.get(label, 0))

        if count == 0:
            weights[label] = 1.0
        else:
            weights[label] = min(
                5.0,
                np.sqrt(total / (len(CLASSES) * count))
            )

    average_weight = np.mean(list(weights.values()))

    if average_weight > 0:
        weights = {
            label: value / average_weight
            for label, value in weights.items()
        }

    return weights


def _training_majority_class(y):
    counts = pd.Series(y).value_counts()

    # Deterministic tie handling follows CLASSES order.
    ordered_counts = counts.reindex(
        CLASSES, fill_value=0
    )

    majority_class = ordered_counts.idxmax()
    majority_count = int(ordered_counts[majority_class])

    majority_share = (
        majority_count / len(y) if len(y) else 0.0
    )

    return majority_class, float(majority_share)


def _fit_model(
    X,
    y,
    use_class_weights=False,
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

    sample_weights = np.ones(n_samples)

    if use_class_weights:
        weight_map = _class_weights(y)
        sample_weights = np.array([
            weight_map[label] for label in y
        ], dtype=float)

    for _ in range(epochs):
        scores = X @ weights + bias
        probabilities = _softmax(scores)

        targets = np.zeros_like(probabilities)
        targets[np.arange(n_samples), y_encoded] = 1

        errors = (
            probabilities - targets
        ) * sample_weights[:, None]

        errors = errors / np.sum(sample_weights)

        grad_weights = (
            X.T @ errors
        ) + regularization * weights

        grad_bias = np.sum(errors, axis=0)

        weights -= learning_rate * grad_weights
        bias -= learning_rate * grad_bias

    return weights, bias


def _metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if len(actual) == 0:
        return {
            "accuracy": 0.0,
            "balanced_accuracy": 0.0,
            "macro_f1": 0.0,
            "macro_precision": 0.0,
        }

    accuracy = float(np.mean(actual == predicted))

    recalls = []
    precisions = []
    f1_scores = []

    for label in CLASSES:
        tp = np.sum(
            (actual == label) & (predicted == label)
        )

        fp = np.sum(
            (actual != label) & (predicted == label)
        )

        fn = np.sum(
            (actual == label) & (predicted != label)
        )

        support = np.sum(actual == label)

        if support == 0:
            continue

        recall = tp / support
        precision = (
            tp / (tp + fp) if (tp + fp) > 0 else 0.0
        )

        if precision + recall > 0:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )
        else:
            f1 = 0.0

        recalls.append(recall)
        precisions.append(precision)
        f1_scores.append(f1)

    return {
        "accuracy": accuracy,
        "balanced_accuracy": (
            float(np.mean(recalls)) if recalls else 0.0
        ),
        "macro_f1": (
            float(np.mean(f1_scores)) if f1_scores else 0.0
        ),
        "macro_precision": (
            float(np.mean(precisions)) if precisions else 0.0
        ),
    }


def run_model_improvement(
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
            {timeframe: feature_frames[timeframe]},
            outcomes,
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

        dataset["horizon_minutes"] = pd.to_numeric(
            dataset["horizon_minutes"], errors="coerce"
        )

        dataset = dataset.dropna(
            subset=[
                "timestamp",
                "feature_available_at",
                "outcome",
                "horizon_minutes",
            ]
        )

        # A feature is usable only after its candle has closed.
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

        # Train and evaluate each horizon independently.
        for horizon in HORIZONS:
            horizon_df = dataset[
                dataset["horizon_minutes"] == horizon
            ].copy()

            if horizon_df.empty:
                continue

            session_dates = sorted(
                horizon_df["session_date"].unique()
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

                train_df = horizon_df[
                    horizon_df["session_date"].isin(train_dates)
                ].copy()

                test_df = horizon_df[
                    horizon_df["session_date"].isin(test_dates)
                ].copy()

                if train_df.empty or test_df.empty:
                    continue

                if train_df["outcome"].nunique() < 2:
                    continue

                try:
                    X_train, X_test, used_features = (
                        _prepare_matrix(train_df, test_df)
                    )

                    y_train = train_df["outcome"].tolist()
                    y_test = test_df["outcome"].tolist()

                    # Majority class is calculated from training data only.
                    train_majority_class, train_majority_share = (
                        _training_majority_class(y_train)
                    )

                    baseline_weights, baseline_bias = _fit_model(
                        X_train,
                        y_train,
                        use_class_weights=False,
                    )

                    weighted_weights, weighted_bias = _fit_model(
                        X_train,
                        y_train,
                        use_class_weights=True,
                    )

                    baseline_probabilities = _softmax(
                        X_test @ baseline_weights + baseline_bias
                    )

                    weighted_probabilities = _softmax(
                        X_test @ weighted_weights + weighted_bias
                    )

                except Exception:
                    continue

                fold_number += 1

                model_outputs = [
                    ("BASELINE", baseline_probabilities),
                    ("CLASS_WEIGHTED", weighted_probabilities),
                ]

                for model_name, probabilities in model_outputs:
                    predicted_indices = np.argmax(
                        probabilities, axis=1
                    )

                    predicted_labels = [
                        CLASSES[index]
                        for index in predicted_indices
                    ]

                    result_metrics = _metrics(
                        y_test,
                        predicted_labels,
                    )

                    fold_details.append({
                        "timeframe_minutes": timeframe,
                        "horizon_minutes": horizon,
                        "model": model_name,
                        "fold": fold_number,
                        "train_sessions": len(train_dates),
                        "test_sessions": len(test_dates),
                        "train_samples": len(train_df),
                        "test_samples": len(test_df),
                        "observations": len(test_df),
                        "train_majority_class": train_majority_class,
                        "train_majority_share": train_majority_share,
                        "accuracy": result_metrics["accuracy"],
                        "balanced_accuracy": result_metrics[
                            "balanced_accuracy"
                        ],
                        "macro_f1": result_metrics["macro_f1"],
                        "macro_precision": result_metrics[
                            "macro_precision"
                        ],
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
                            "horizon_minutes": horizon,
                            "model": model_name,
                            "fold": fold_number,
                            "train_majority_class": train_majority_class,
                            "train_majority_share": train_majority_share,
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

        for (
            timeframe,
            horizon,
            model_name,
        ), group in predictions.groupby(
            [
                "timeframe_minutes",
                "horizon_minutes",
                "model",
            ]
        ):
            result_metrics = _metrics(
                group["outcome"].tolist(),
                group["predicted_outcome"].tolist(),
            )

            summary_rows.append({
                "timeframe_minutes": timeframe,
                "horizon_minutes": horizon,
                "model": model_name,
                "samples": len(group),
                "accuracy": result_metrics["accuracy"],
                "balanced_accuracy": result_metrics[
                    "balanced_accuracy"
                ],
                "macro_f1": result_metrics["macro_f1"],
                "macro_precision": result_metrics[
                    "macro_precision"
                ],
            })

        summary = pd.DataFrame(summary_rows)

    return {
        "summary": summary,
        "predictions": predictions,
        "fold_details": folds,
        "status": (
            "MODEL IMPROVEMENT COMPLETED"
            if not predictions.empty
            else "INSUFFICIENT MODEL IMPROVEMENT DATA"
        ),
    }
        
    

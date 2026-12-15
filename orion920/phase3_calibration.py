
import numpy as np
import pandas as pd


CLASSES = ["DOWN", "FLAT", "UP"]

PROBABILITY_COLUMNS = [
    "probability_down",
    "probability_flat",
    "probability_up",
]

REQUIRED_COLUMNS = [
    "timestamp",
    "outcome",
    "timeframe_minutes",
    "horizon_minutes",
    "model",
    "fold",
]


def _empty_result(message):
    return {
        "status": "INSUFFICIENT_DATA",
        "message": message,
        "summary": pd.DataFrame(),
        "reliability": pd.DataFrame(),
        "class_reliability": pd.DataFrame(),
        "quality": {},
    }


def _prepare_predictions(improvement_result):
    if not isinstance(improvement_result, dict):
        raise TypeError(
            "improvement_result must be a dictionary."
        )

    predictions = improvement_result.get("predictions")

    if not isinstance(predictions, pd.DataFrame):
        raise ValueError(
            "Predictions DataFrame is unavailable."
        )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = predictions.copy()
    original_rows = len(df)

    # Use explicit probability columns only.
    if not all(
        col in df.columns for col in PROBABILITY_COLUMNS
    ):
        if "probabilities" not in df.columns:
            raise ValueError(
                "Probability columns are unavailable."
            )

        probability_values = df["probabilities"].apply(
            lambda value: (
                value
                if isinstance(value, (list, tuple, np.ndarray))
                and len(value) == 3
                else [np.nan, np.nan, np.nan]
            )
        )

        probability_matrix = np.asarray(
            probability_values.tolist(),
            dtype=float,
        )

        for index, column in enumerate(
            PROBABILITY_COLUMNS
        ):
            df[column] = probability_matrix[:, index]

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True,
    ).dt.tz_convert("Asia/Kolkata")

    df["outcome"] = (
        df["outcome"].astype(str).str.upper().str.strip()
    )

    df["model"] = (
        df["model"].astype(str).str.upper().str.strip()
    )

    for col in [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
    ]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    for col in PROBABILITY_COLUMNS:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(
        subset=REQUIRED_COLUMNS + PROBABILITY_COLUMNS
    ).copy()

    for col in [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
    ]:
        df[col] = df[col].astype(int)

    df = df[
        df["outcome"].isin(CLASSES)
        & df["model"].isin(
            ["BASELINE", "CLASS_WEIGHTED"]
        )
    ].copy()

    probability_matrix = df[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    finite_rows = np.isfinite(
        probability_matrix
    ).all(axis=1)

    in_range_rows = (
        (probability_matrix >= 0).all(axis=1)
        & (probability_matrix <= 1).all(axis=1)
    )

    positive_sum_rows = (
        probability_matrix.sum(axis=1) > 0
    )

    valid_probability_rows = (
        finite_rows
        & in_range_rows
        & positive_sum_rows
    )

    df = df.loc[valid_probability_rows].copy()

    probability_matrix = df[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    row_sums = probability_matrix.sum(axis=1)

    # Normalize only small floating-point sum deviations.
    df[PROBABILITY_COLUMNS] = (
        probability_matrix / row_sums[:, None]
    )

    duplicate_keys = [
        "timestamp",
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "fold",
    ]

    duplicates = int(
        df.duplicated(duplicate_keys).sum()
    )

    df = df.drop_duplicates(
        duplicate_keys,
        keep="first",
    )

    quality = {
        "input_rows": int(original_rows),
        "valid_rows": int(len(df)),
        "removed_rows": int(original_rows - len(df)),
        "duplicate_rows_removed": duplicates,
    }

    return df, quality


def _multiclass_brier(actual, probabilities):
    targets = np.column_stack([
        (actual == label).astype(float)
        for label in CLASSES
    ])

    return float(
        np.mean(
            np.sum(
                (probabilities - targets) ** 2,
                axis=1,
            )
        )
    )


def _log_loss(actual, probabilities):
    targets = np.array([
        CLASSES.index(label)
        for label in actual
    ])

    clipped = np.clip(
        probabilities,
        1e-15,
        1.0,
    )

    selected = clipped[
        np.arange(len(targets)),
        targets,
    ]

    return float(-np.mean(np.log(selected)))


def _class_reliability(actual, probabilities, bins=10):
    records = []

    for index, label in enumerate(CLASSES):
        class_probability = probabilities[:, index]
        class_actual = (
            actual == label
        ).astype(float)

        bin_edges = np.linspace(
            0.0, 1.0, bins + 1
        )

        bin_ids = np.digitize(
            class_probability,
            bin_edges[1:-1],
            right=False,
        )

        for bin_number in range(bins):
            mask = bin_ids == bin_number

            if not mask.any():
                continue

            records.append({
                "class": label,
                "bin": bin_number + 1,
                "samples": int(mask.sum()),
                "mean_confidence": float(
                    class_probability[mask].mean()
                ),
                "actual_frequency": float(
                    class_actual[mask].mean()
                ),
                "calibration_gap": float(
                    class_probability[mask].mean()
                    - class_actual[mask].mean()
                ),
            })

    return pd.DataFrame(records)


def _expected_calibration_error(reliability):
    if reliability.empty:
        return np.nan

    total = reliability["samples"].sum()

    if total <= 0:
        return np.nan

    # Class-wise one-vs-rest ECE.
    class_errors = []

    for _, group in reliability.groupby("class"):
        error = np.sum(
            group["samples"]
            * np.abs(group["calibration_gap"])
        ) / group["samples"].sum()

        class_errors.append(error)

    return float(np.mean(class_errors))


def _evaluate_group(group):
    actual = group["outcome"].to_numpy()

    probabilities = group[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    predicted_indices = np.argmax(
        probabilities, axis=1
    )

    predicted_labels = np.array([
        CLASSES[index]
        for index in predicted_indices
    ])

    confidence = probabilities.max(axis=1)

    correct = (
        predicted_labels == actual
    ).astype(float)

    reliability = _class_reliability(
        actual,
        probabilities,
    )

    ece = _expected_calibration_error(
        reliability
    )

    return {
        "observations": int(len(group)),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "multiclass_brier_score": _multiclass_brier(
            actual, probabilities
        ),
        "log_loss": _log_loss(
            actual, probabilities
        ),
        "classwise_ece": ece,
    }, reliability


def analyze_probability_calibration(improvement_result):
    """
    Phase 3.3:
    Out-of-sample probability calibration audit.

    This function evaluates existing probabilities.
    It does not fit or apply a calibration model.
    Research only.
    """

    df, quality = _prepare_predictions(
        improvement_result
    )

    if df.empty:
        return _empty_result(
            "No valid probability predictions available."
        )

    summary_records = []
    reliability_frames = []

    group_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
    ]

    for keys, group in df.groupby(group_columns):
        timeframe, horizon, model = keys

        metrics, reliability = _evaluate_group(
            group
        )

        summary_records.append({
            "timeframe_minutes": int(timeframe),
            "horizon_minutes": int(horizon),
            "model": model,
            **metrics,
        })

        if not reliability.empty:
            reliability = reliability.copy()
            reliability["timeframe_minutes"] = int(
                timeframe
            )
            reliability["horizon_minutes"] = int(
                horizon
            )
            reliability["model"] = model

            reliability_frames.append(
                reliability
            )

    summary = pd.DataFrame(summary_records)

    reliability_table = (
        pd.concat(
            reliability_frames,
            ignore_index=True,
        )
        if reliability_frames
        else pd.DataFrame()
    )

    # Overall class-wise reliability by model,
    # timeframe and horizon.
    class_reliability = reliability_table.copy()

    if summary.empty:
        status = "INSUFFICIENT_DATA"
    else:
        status = "CALIBRATION_AUDIT_COMPLETED"

    return {
        "status": status,
        "message": (
            "Out-of-sample probability calibration audit "
            "completed. No calibrator has been fitted. "
            "Results are research-only."
        ),
        "summary": summary,
        "reliability": reliability_table,
        "class_reliability": class_reliability,
        "quality": quality,
        "research_only": True,
        "calibrator_fitted": False,
  }
  

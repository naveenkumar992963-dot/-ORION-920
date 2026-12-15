
import numpy as np
import pandas as pd

from .phase2_signal_research import (
    build_feature_outcome_dataset,
    TIMEFRAMES,
    HORIZONS,
)


def _normalize_timestamp(series):
    values = pd.to_datetime(series, errors="coerce")

    try:
        if values.dt.tz is None:
            values = values.dt.tz_localize(
                "Asia/Kolkata"
            )
        else:
            values = values.dt.tz_convert(
                "Asia/Kolkata"
            )
    except (AttributeError, TypeError):
        values = pd.to_datetime(
            series, errors="coerce", utc=True
        ).dt.tz_convert("Asia/Kolkata")

    return values


def _result(name, passed, details, severity="WARNING"):
    return {
        "check": name,
        "status": "PASS" if passed else "WARNING",
        "severity": "INFO" if passed else severity,
        "details": str(details),
    }


def _audit_feature_frame(frame, timeframe):
    results = []

    if frame is None or frame.empty:
        results.append(_result(
            f"{timeframe}M feature data available",
            False,
            "Feature frame is empty or unavailable.",
            "CRITICAL",
        ))
        return results

    required = [
        "timestamp",
        "feature_available_at",
    ]

    missing = [
        col for col in required if col not in frame.columns
    ]

    results.append(_result(
        f"{timeframe}M required timing columns",
        not missing,
        (
            "All timing columns are present."
            if not missing
            else f"Missing columns: {missing}"
        ),
        "CRITICAL",
    ))

    if missing:
        return results

    data = frame.copy()

    data["timestamp"] = _normalize_timestamp(
        data["timestamp"]
    )

    data["feature_available_at"] = _normalize_timestamp(
        data["feature_available_at"]
    )

    invalid_timestamps = (
        data["timestamp"].isna()
        | data["feature_available_at"].isna()
    )

    results.append(_result(
        f"{timeframe}M timestamp validity",
        not invalid_timestamps.any(),
        f"Invalid timestamp rows: {int(invalid_timestamps.sum())}",
        "CRITICAL",
    ))

    valid = data.loc[~invalid_timestamps].copy()

    expected_available = (
        valid["timestamp"]
        + pd.to_timedelta(timeframe, unit="min")
    )

    availability_match = (
        valid["feature_available_at"] == expected_available
    )

    results.append(_result(
        f"{timeframe}M feature availability alignment",
        bool(availability_match.all()),
        (
            f"Matching rows: {int(availability_match.sum())}; "
            f"Mismatched rows: {int((~availability_match).sum())}"
        ),
        "CRITICAL",
    ))

    duplicate_count = int(
        valid["timestamp"].duplicated().sum()
    )

    results.append(_result(
        f"{timeframe}M duplicate feature timestamps",
        duplicate_count == 0,
        f"Duplicate timestamps: {duplicate_count}",
        "CRITICAL",
    ))

    return results


def _build_audit_dataset(feature_frames, outcomes):
    frames = []

    for timeframe in TIMEFRAMES:
        if timeframe not in feature_frames:
            continue

        try:
            current = build_feature_outcome_dataset(
    {timeframe: feature_frames[timeframe]},
    outcomes,
            )

            if current is not None and not current.empty:
                current = current.copy()
                current["audit_timeframe"] = timeframe
                frames.append(current)

        except Exception as exc:
            continue

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
    )


def _audit_dataset(dataset):
    results = []

    if dataset is None or dataset.empty:
        results.append(_result(
            "Aligned feature-outcome dataset",
            False,
            "No aligned dataset could be constructed.",
            "CRITICAL",
        ))
        return results

    required = [
        "timestamp",
        "feature_available_at",
        "timeframe_minutes",
        "horizon_minutes",
        "outcome",
    ]

    missing = [
        col for col in required if col not in dataset.columns
    ]

    results.append(_result(
        "Dataset required columns",
        not missing,
        (
            "All required columns are present."
            if not missing
            else f"Missing columns: {missing}"
        ),
        "CRITICAL",
    ))

    if missing:
        return results

    data = dataset.copy()

    data["timestamp"] = _normalize_timestamp(
        data["timestamp"]
    )

    data["feature_available_at"] = _normalize_timestamp(
        data["feature_available_at"]
    )

    invalid_time = (
        data["timestamp"].isna()
        | data["feature_available_at"].isna()
    )

    results.append(_result(
        "Dataset timestamp validity",
        not invalid_time.any(),
        f"Invalid rows: {int(invalid_time.sum())}",
        "CRITICAL",
    ))

    valid = data.loc[~invalid_time].copy()

    timeframe_values = pd.to_numeric(
        valid["timeframe_minutes"], errors="coerce"
    )

    horizon_values = pd.to_numeric(
        valid["horizon_minutes"], errors="coerce"
    )

    valid["timeframe_minutes"] = timeframe_values
    valid["horizon_minutes"] = horizon_values

    invalid_intervals = (
        ~valid["timeframe_minutes"].isin(TIMEFRAMES)
        | ~valid["horizon_minutes"].isin(HORIZONS)
    )

    results.append(_result(
        "Valid timeframe and horizon values",
        not invalid_intervals.any(),
        f"Invalid timeframe/horizon rows: {int(invalid_intervals.sum())}",
        "CRITICAL",
    ))

    expected_available = (
        valid["timestamp"]
        + pd.to_timedelta(
            valid["timeframe_minutes"], unit="min"
        )
    )

    availability_match = (
        valid["feature_available_at"] == expected_available
    )

    results.append(_result(
        "Feature completion time alignment",
        bool(availability_match.all()),
        (
            f"Matching rows: {int(availability_match.sum())}; "
            f"Mismatched rows: {int((~availability_match).sum())}"
        ),
        "CRITICAL",
    ))

    unavailable_before_close = (
        valid["feature_available_at"] <= valid["timestamp"]
    )

    results.append(_result(
        "No feature used before candle completion",
        not unavailable_before_close.any(),
        (
            "No feature timestamp is earlier than or equal "
            "to its candle start."
            if not unavailable_before_close.any()
            else (
                "Invalid rows: "
                f"{int(unavailable_before_close.sum())}"
            )
        ),
        "CRITICAL",
    ))

    duplicate_keys = [
        "timestamp",
        "timeframe_minutes",
        "horizon_minutes",
    ]

    duplicate_count = int(
        valid.duplicated(
            subset=duplicate_keys
        ).sum()
    )

    results.append(_result(
        "Unique feature-outcome keys",
        duplicate_count == 0,
        f"Duplicate keys: {duplicate_count}",
        "CRITICAL",
    ))

    invalid_labels = ~valid["outcome"].isin(
        ["DOWN", "FLAT", "UP"]
    )

    results.append(_result(
        "Valid target labels",
        not invalid_labels.any(),
        f"Invalid labels: {int(invalid_labels.sum())}",
        "CRITICAL",
    ))

    # Check future target timestamp when the builder provides it.
    if "future_timestamp" in valid.columns:
        valid["future_timestamp"] = _normalize_timestamp(
            valid["future_timestamp"]
        )

        invalid_future = (
            valid["future_timestamp"].isna()
            | (
                valid["future_timestamp"]
                <= valid["feature_available_at"]
            )
        )

        results.append(_result(
            "Target occurs after feature availability",
            not invalid_future.any(),
            f"Invalid target timestamps: {int(invalid_future.sum())}",
            "CRITICAL",
        ))
    else:
        results.append(_result(
            "Explicit future target timestamp",
            False,
            (
                "future_timestamp is not available in the "
                "aligned dataset. Exact target-time alignment "
                "cannot be verified by this check."
            ),
            "WARNING",
        ))

    # Feature names are checked only as a heuristic.
    suspicious_terms = [
        "future",
        "target",
        "label",
        "outcome",
        "forward",
    ]

            feature_columns = [
        col for col in valid.columns
        if col not in [
            "timestamp",
            "feature_available_at",
            "timeframe_minutes",
            "horizon_minutes",
            "outcome",
            "future_points",
            "future_return",
            "future_timestamp",
            "future_close",
            "audit_timeframe",
        ]
    ]
        
    

    suspicious_columns = [
        col for col in feature_columns
        if any(
            term in col.lower()
            for term in suspicious_terms
        )
    ]

    results.append(_result(
        "Suspicious feature-name scan",
        len(suspicious_columns) == 0,
        (
            "No suspicious feature names found."
            if not suspicious_columns
            else f"Review these columns: {suspicious_columns}"
        ),
        "WARNING",
    ))

    return results


def _audit_predictions(improvement_result):
    results = []

    if not improvement_result:
        results.append(_result(
            "Model predictions available",
            False,
            "No model improvement result supplied.",
            "CRITICAL",
        ))
        return results

    predictions = improvement_result.get(
        "predictions", pd.DataFrame()
    )

    if predictions is None or predictions.empty:
        results.append(_result(
            "Model predictions available",
            False,
            "Prediction dataframe is empty.",
            "CRITICAL",
        ))
        return results

    required = [
        "timestamp",
        "feature_available_at",
        "prediction_time",
        "outcome",
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "fold",
        "predicted_outcome",
    ]

    missing = [
        col for col in required if col not in predictions.columns
    ]

    results.append(_result(
        "Prediction required columns",
        not missing,
        (
            "All required prediction columns are present."
            if not missing
            else f"Missing columns: {missing}"
        ),
        "CRITICAL",
    ))

    if missing:
        return results

    data = predictions.copy()

    for col in [
        "timestamp",
        "feature_available_at",
        "prediction_time",
    ]:
        data[col] = _normalize_timestamp(data[col])

    invalid_times = data[
        [
            "timestamp",
            "feature_available_at",
            "prediction_time",
        ]
    ].isna().any(axis=1)

    results.append(_result(
        "Prediction timestamp validity",
        not invalid_times.any(),
        f"Invalid prediction rows: {int(invalid_times.sum())}",
        "CRITICAL",
    ))

    valid = data.loc[~invalid_times].copy()

    availability_match = (
        valid["prediction_time"]
        == valid["feature_available_at"]
    )

    results.append(_result(
        "Prediction time equals feature availability",
        bool(availability_match.all()),
        (
            f"Matching rows: {int(availability_match.sum())}; "
            f"Mismatched rows: {int((~availability_match).sum())}"
        ),
        "CRITICAL",
    ))

    prediction_before_close = (
        valid["prediction_time"] <= valid["timestamp"]
    )

    results.append(_result(
        "Prediction not made before candle completion",
        not prediction_before_close.any(),
        f"Invalid rows: {int(prediction_before_close.sum())}",
        "CRITICAL",
    ))

    invalid_labels = (
        ~valid["outcome"].isin(["DOWN", "FLAT", "UP"])
        | ~valid["predicted_outcome"].isin(
            ["DOWN", "FLAT", "UP"]
        )
    )

    results.append(_result(
        "Prediction and actual labels valid",
        not invalid_labels.any(),
        f"Invalid label rows: {int(invalid_labels.sum())}",
        "CRITICAL",
    ))

    duplicate_keys = [
        "timestamp",
        "timeframe_minutes",
        "horizon_minutes",
        "model",
    ]

    duplicate_count = int(
        valid.duplicated(subset=duplicate_keys).sum()
    )

    results.append(_result(
        "Unique prediction records",
        duplicate_count == 0,
        f"Duplicate prediction records: {duplicate_count}",
        "CRITICAL",
    ))

    invalid_horizons = (
        ~pd.to_numeric(
            valid["horizon_minutes"], errors="coerce"
        ).isin(HORIZONS)
    )

    results.append(_result(
        "Prediction horizons valid",
        not invalid_horizons.any(),
        f"Invalid horizon rows: {int(invalid_horizons.sum())}",
        "CRITICAL",
    ))

    invalid_timeframes = (
        ~pd.to_numeric(
            valid["timeframe_minutes"], errors="coerce"
        ).isin(TIMEFRAMES)
    )

    results.append(_result(
        "Prediction timeframes valid",
        not invalid_timeframes.any(),
        f"Invalid timeframe rows: {int(invalid_timeframes.sum())}",
        "CRITICAL",
    ))

    if "probability_down" in valid.columns and (
        "probability_flat" in valid.columns
    ) and ("probability_up" in valid.columns):
        probability_columns = [
            "probability_down",
            "probability_flat",
            "probability_up",
        ]

        probability_data = valid[
            probability_columns
        ].apply(pd.to_numeric, errors="coerce")

        probability_sums = probability_data.sum(axis=1)

        invalid_probabilities = (
            probability_data.isna().any(axis=1)
            | (probability_data < 0).any(axis=1)
            | (probability_data > 1).any(axis=1)
            | ~np.isclose(
                probability_sums,
                1.0,
                atol=1e-5,
            )
        )

        results.append(_result(
            "Prediction probabilities valid",
            not invalid_probabilities.any(),
            f"Invalid probability rows: {int(invalid_probabilities.sum())}",
            "CRITICAL",
        ))
    else:
        results.append(_result(
            "Prediction probabilities available",
            False,
            "One or more class probability columns are missing.",
            "WARNING",
        ))

    folds = improvement_result.get(
        "fold_details", pd.DataFrame()
    )

    if folds is not None and not folds.empty:
        fold_required = [
            "timeframe_minutes",
            "horizon_minutes",
            "model",
            "fold",
        ]

        missing_fold_columns = [
            col for col in fold_required
            if col not in folds.columns
        ]

        results.append(_result(
            "Fold audit columns",
            not missing_fold_columns,
            (
                "Fold audit columns are available."
                if not missing_fold_columns
                else f"Missing: {missing_fold_columns}"
            ),
            "WARNING",
        ))

        if not missing_fold_columns:
            prediction_folds = valid[
                [
                    "timeframe_minutes",
                    "horizon_minutes",
                    "model",
                    "fold",
                ]
            ].drop_duplicates()

            audit_folds = folds[
                fold_required
            ].drop_duplicates()

            missing_prediction_folds = (
                prediction_folds.merge(
                    audit_folds,
                    on=fold_required,
                    how="left",
                    indicator=True,
                )["_merge"] == "left_only"
            ).sum()

            results.append(_result(
                "Prediction fold coverage",
                int(missing_prediction_folds) == 0,
                (
                    "All prediction folds have matching "
                    f"fold audit rows. Missing: {int(missing_prediction_folds)}"
                ),
                "WARNING",
            ))

    return results


def run_phase3_audit(
    feature_frames,
    outcomes,
    improvement_result=None,
):
    checks = []

    # Feature-frame timing checks.
    for timeframe in TIMEFRAMES:
        frame = feature_frames.get(timeframe)

        checks.extend(
            _audit_feature_frame(frame, timeframe)
        )

    # Build and audit the aligned dataset.
    dataset = _build_audit_dataset(
        feature_frames,
        outcomes,
    )

    checks.extend(
        _audit_dataset(dataset)
    )

    # Audit model predictions and folds.
    checks.extend(
        _audit_predictions(improvement_result)
    )

    checks_df = pd.DataFrame(checks)

    if checks_df.empty:
        passed = 0
        warnings = 0
    else:
        passed = int(
            (checks_df["status"] == "PASS").sum()
        )

        warnings = int(
            (checks_df["status"] == "WARNING").sum()
        )

    summary = {
        "total_checks": len(checks_df),
        "passed": passed,
        "warnings": warnings,
        "failed": 0,
        "dataset_rows": (
            len(dataset) if dataset is not None else 0
        ),
        "prediction_rows": (
            len(improvement_result.get(
                "predictions", pd.DataFrame()
            ))
            if improvement_result else 0
        ),
    }

    status = (
        "PASS"
        if warnings == 0 and passed > 0
        else "WARNING"
    )

    return {
        "status": status,
        "checks": checks_df,
        "summary": summary,
        "dataset": dataset,
    }
    

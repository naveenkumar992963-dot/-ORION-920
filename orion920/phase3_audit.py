
from __future__ import annotations

import pandas as pd

from orion920.phase2_signal_research import (
    build_feature_outcome_dataset,
)


def _result(name, passed, details, severity="INFO"):
    return {
        "check": name,
        "status": "PASS" if passed else "WARNING",
        "severity": severity,
        "details": details,
    }


def _normalize_timestamp(series):
    values = pd.to_datetime(
        series,
        errors="coerce",
    )

    if values.dt.tz is None:
        return values.dt.tz_localize(
            "Asia/Kolkata"
        )

    return values.dt.tz_convert(
        "Asia/Kolkata"
    )


def run_phase3_audit(
    feature_frames,
    outcomes,
    improvement_result=None,
):
    """
    Phase 3.0:
    Data leakage and validation audit.

    Research diagnostics only.
    Does not generate trading signals.
    """

    checks = []

    report = {
        "status": "Audit could not be completed.",
        "checks": pd.DataFrame(),
        "summary": {},
        "dataset": pd.DataFrame(),
    }

    # ------------------------------------------
    # 1. BUILD FEATURE-OUTCOME DATASET
    # ------------------------------------------

    try:
        dataset = build_feature_outcome_dataset(
            feature_frames,
            outcomes,
        )

    except Exception as error:
        checks.append(
            _result(
                "Dataset construction",
                False,
                f"{type(error).__name__}: {error}",
                "CRITICAL",
            )
        )

        report["checks"] = pd.DataFrame(checks)
        return report

    if dataset is None or dataset.empty:
        checks.append(
            _result(
                "Dataset availability",
                False,
                "No matched feature-outcome rows found.",
                "CRITICAL",
            )
        )

        report["checks"] = pd.DataFrame(checks)
        return report

    dataset = dataset.copy()

    checks.append(
        _result(
            "Dataset availability",
            True,
            f"{len(dataset)} matched rows available.",
        )
    )

    # ------------------------------------------
    # 2. REQUIRED COLUMNS
    # ------------------------------------------

    required = [
        "timestamp",
        "outcome",
        "timeframe_minutes",
        "horizon_minutes",
    ]

    missing = [
        column
        for column in required
        if column not in dataset.columns
    ]

    checks.append(
        _result(
            "Required columns",
            not missing,
            (
                "All required columns are present."
                if not missing
                else f"Missing columns: {missing}"
            ),
            "CRITICAL" if missing else "INFO",
        )
    )

    if missing:
        report["checks"] = pd.DataFrame(checks)
        return report

    # ------------------------------------------
    # 3. TIMESTAMP VALIDATION
    # ------------------------------------------

    dataset["timestamp"] = _normalize_timestamp(
        dataset["timestamp"]
    )

    invalid_timestamps = int(
        dataset["timestamp"].isna().sum()
    )

    checks.append(
        _result(
            "Timestamp validity",
            invalid_timestamps == 0,
            f"Invalid timestamps: {invalid_timestamps}",
            "CRITICAL" if invalid_timestamps else "INFO",
        )
    )

    dataset = dataset.dropna(
        subset=["timestamp"]
    ).copy()

    # ------------------------------------------
    # 4. DUPLICATE FEATURE-OUTCOME KEYS
    # ------------------------------------------

    key_columns = [
        "timestamp",
        "timeframe_minutes",
        "horizon_minutes",
    ]

    duplicate_count = int(
        dataset.duplicated(
            subset=key_columns
        ).sum()
    )

    checks.append(
        _result(
            "Duplicate dataset keys",
            duplicate_count == 0,
            f"Duplicate rows: {duplicate_count}",
            "WARNING" if duplicate_count else "INFO",
        )
    )

    # ------------------------------------------
    # 5. TARGET VALIDATION
    # ------------------------------------------

    allowed_outcomes = {
        "DOWN",
        "FLAT",
        "UP",
    }

    invalid_outcomes = int(
        (~dataset["outcome"].isin(
            allowed_outcomes
        )).sum()
    )

    checks.append(
        _result(
            "Target label validity",
            invalid_outcomes == 0,
            f"Invalid target labels: {invalid_outcomes}",
            "WARNING" if invalid_outcomes else "INFO",
        )
    )

    # ------------------------------------------
    # 6. SUSPICIOUS FEATURE NAMES
    # ------------------------------------------

    excluded_names = {
        "outcome",
        "future_points",
        "session_date",
        "fold",
        "predicted_outcome",
        "probability_up",
        "probability_down",
        "probability_flat",
    }

    suspicious_terms = (
        "future",
        "target",
        "label",
        "forward",
        "next_close",
        "future_return",
    )

    suspicious_columns = []

    for column in dataset.columns:
        name = str(column).lower()

        if name in excluded_names:
            continue

        if any(
            term in name
            for term in suspicious_terms
        ):
            suspicious_columns.append(column)

    checks.append(
        _result(
            "Suspicious feature names",
            len(suspicious_columns) == 0,
            (
                "No suspicious feature names found."
                if not suspicious_columns
                else (
                    "Review these columns manually: "
                    f"{suspicious_columns}"
                )
            ),
            (
                "WARNING"
                if suspicious_columns
                else "INFO"
            ),
        )
    )

    # ------------------------------------------
    # 7. FEATURE FRAME TIMESTAMP CHECK
    # ------------------------------------------

    feature_timestamp_errors = []

    if isinstance(feature_frames, dict):

        for timeframe, frame in feature_frames.items():

            if not isinstance(frame, pd.DataFrame):
                feature_timestamp_errors.append(
                    f"{timeframe}: not a DataFrame"
                )
                continue

            if "timestamp" not in frame.columns:
                feature_timestamp_errors.append(
                    f"{timeframe}: timestamp missing"
                )
                continue

            parsed = _normalize_timestamp(
                frame["timestamp"]
            )

            if parsed.isna().any():
                feature_timestamp_errors.append(
                    f"{timeframe}: invalid timestamps"
                )

    checks.append(
        _result(
            "Feature timestamp integrity",
            len(feature_timestamp_errors) == 0,
            (
                "Feature timestamps are parseable."
                if not feature_timestamp_errors
                else str(feature_timestamp_errors)
            ),
            (
                "WARNING"
                if feature_timestamp_errors
                else "INFO"
            ),
        )
    )

    # ------------------------------------------
    # 8. PREDICTION AUDIT
    # ------------------------------------------

    predictions = pd.DataFrame()

    if isinstance(improvement_result, dict):

        predictions = improvement_result.get(
            "predictions",
            pd.DataFrame(),
        )

    if (
        isinstance(predictions, pd.DataFrame)
        and not predictions.empty
    ):

        prediction_required = [
            "timestamp",
            "timeframe_minutes",
            "horizon_minutes",
            "model",
            "outcome",
            "predicted_outcome",
            "fold",
        ]

        missing_predictions = [
            column
            for column in prediction_required
            if column not in predictions.columns
        ]

        checks.append(
            _result(
                "Prediction columns",
                not missing_predictions,
                (
                    "Required prediction columns present."
                    if not missing_predictions
                    else str(missing_predictions)
                ),
                (
                    "WARNING"
                    if missing_predictions
                    else "INFO"
                ),
            )
        )

        if not missing_predictions:

            pred = predictions.copy()

            pred["timestamp"] = _normalize_timestamp(
                pred["timestamp"]
            )

            invalid_prediction_times = int(
                pred["timestamp"].isna().sum()
            )

            checks.append(
                _result(
                    "Prediction timestamp validity",
                    invalid_prediction_times == 0,
                    (
                        "Invalid prediction timestamps: "
                        f"{invalid_prediction_times}"
                    ),
                    (
                        "WARNING"
                        if invalid_prediction_times
                        else "INFO"
                    ),
                )
            )

            prediction_keys = [
                "timestamp",
                "timeframe_minutes",
                "horizon_minutes",
                "model",
            ]

            duplicate_predictions = int(
                pred.duplicated(
                    subset=prediction_keys
                ).sum()
            )

            checks.append(
                _result(
                    "Duplicate predictions",
                    duplicate_predictions == 0,
                    (
                        "Duplicate prediction rows: "
                        f"{duplicate_predictions}"
                    ),
                    (
                        "WARNING"
                        if duplicate_predictions
                        else "INFO"
                    ),
                )
            )

            invalid_prediction_labels = int(
                (
                    ~pred["predicted_outcome"].isin(
                        allowed_outcomes
                    )
                ).sum()
            )

            checks.append(
                _result(
                    "Prediction label validity",
                    invalid_prediction_labels == 0,
                    (
                        "Invalid predictions: "
                        f"{invalid_prediction_labels}"
                    ),
                    (
                        "WARNING"
                        if invalid_prediction_labels
                        else "INFO"
                    ),
                )
            )

            fold_counts = (
                pred.groupby(
                    [
                        "timeframe_minutes",
                        "horizon_minutes",
                        "model",
                    ]
                )["fold"]
                .nunique()
            )

            checks.append(
                _result(
                    "Walk-forward fold coverage",
                    not fold_counts.empty,
                    (
                        f"Model configurations audited: "
                        f"{len(fold_counts)}"
                    ),
                )
            )

    else:
        checks.append(
            _result(
                "Prediction audit",
                False,
                "No model predictions supplied.",
                "WARNING",
            )
        )

    # ------------------------------------------
    # 9. FINAL REPORT
    # ------------------------------------------

    checks_df = pd.DataFrame(checks)

    warning_count = int(
        (checks_df["status"] == "WARNING").sum()
    )

    failed_count = int(
        (checks_df["status"] == "FAIL").sum()
    )

    critical_count = int(
        (
            checks_df["severity"] == "CRITICAL"
        ).sum()
    )

    report["checks"] = checks_df

    report["dataset"] = dataset

    report["summary"] = {
        "total_checks": len(checks_df),
        "passed": int(
            (checks_df["status"] == "PASS").sum()
        ),
        "warnings": warning_count,
        "failed": failed_count,
        "critical": critical_count,
        "dataset_rows": len(dataset),
        "prediction_rows": (
            len(predictions)
            if isinstance(predictions, pd.DataFrame)
            else 0
        ),
    }

    if critical_count or failed_count:
        report["status"] = (
            "Audit found critical issues. "
            "Review before further validation."
        )

    elif warning_count:
        report["status"] = (
            "Audit completed with warnings. "
            "Manual review is required."
        )

    else:
        report["status"] = (
            "Structural audit checks passed. "
            "This does not prove absence of data leakage."
        )

    return report
          


import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp",
    "outcome",
    "predicted_outcome",
    "timeframe_minutes",
    "horizon_minutes",
    "model",
    "fold",
]

VALID_CLASSES = ["DOWN", "FLAT", "UP"]
VALID_MODELS = ["BASELINE", "CLASS_WEIGHTED"]


def _empty_result(message):
    return {
        "status": "INSUFFICIENT_DATA",
        "message": message,
        "paired_comparison": pd.DataFrame(),
        "fold_metrics": pd.DataFrame(),
        "temporal_analysis": pd.DataFrame(),
        "uncertainty": pd.DataFrame(),
        "baseline_reference": {
            "status": "NOT_AVAILABLE",
            "reason": (
                "Training-fold majority class is not currently "
                "stored in the model improvement output."
            ),
        },
        "data_quality": {},
        "summary": {},
    }


def _macro_f1(actual, predicted):
    scores = []

    for label in VALID_CLASSES:
        tp = ((actual == label) & (predicted == label)).sum()
        fp = ((actual != label) & (predicted == label)).sum()
        fn = ((actual == label) & (predicted != label)).sum()

        denominator = (2 * tp) + fp + fn
        score = (2 * tp / denominator) if denominator else 0.0
        scores.append(score)

    return float(np.mean(scores))


def _balanced_accuracy(actual, predicted):
    recalls = []

    for label in VALID_CLASSES:
        mask = actual == label

        if mask.sum() == 0:
            continue

        recalls.append(
            float((predicted[mask] == label).mean())
        )

    if not recalls:
        return np.nan

    return float(np.mean(recalls))


def _calculate_metrics(group):
    actual = group["outcome"].to_numpy()
    predicted = group["predicted_outcome"].to_numpy()

    return {
        "observations": int(len(group)),
        "accuracy": float(np.mean(actual == predicted)),
        "balanced_accuracy": _balanced_accuracy(
            actual, predicted
        ),
        "macro_f1": _macro_f1(actual, predicted),
    }


def _prepare_predictions(improvement_result):
    if not isinstance(improvement_result, dict):
        raise TypeError(
            "improvement_result must be a dictionary."
        )

    predictions = improvement_result.get("predictions")

    if not isinstance(predictions, pd.DataFrame):
        raise ValueError(
            "improvement_result['predictions'] must be a DataFrame."
        )

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    df = predictions.copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True,
    ).dt.tz_convert("Asia/Kolkata")

    df["outcome"] = (
        df["outcome"].astype(str).str.upper().str.strip()
    )
    df["predicted_outcome"] = (
        df["predicted_outcome"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df["timeframe_minutes"] = pd.to_numeric(
        df["timeframe_minutes"], errors="coerce"
    )
    df["horizon_minutes"] = pd.to_numeric(
        df["horizon_minutes"], errors="coerce"
    )
    df["fold"] = pd.to_numeric(
        df["fold"], errors="coerce"
    )

    original_rows = len(df)

    df = df.dropna(
        subset=[
            "timestamp",
            "timeframe_minutes",
            "horizon_minutes",
            "fold",
        ]
    ).copy()

    df["fold"] = df["fold"].astype(int)
    df["timeframe_minutes"] = (
        df["timeframe_minutes"].astype(int)
    )
    df["horizon_minutes"] = (
        df["horizon_minutes"].astype(int)
    )

    df["model"] = (
        df["model"].astype(str).str.upper().str.strip()
    )

    df = df[
        df["outcome"].isin(VALID_CLASSES)
        & df["predicted_outcome"].isin(VALID_CLASSES)
        & df["model"].isin(VALID_MODELS)
    ].copy()

    duplicate_keys = [
        "timestamp",
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "fold",
    ]

    duplicate_count = int(
        df.duplicated(duplicate_keys).sum()
    )

    df = df.drop_duplicates(
        subset=duplicate_keys,
        keep="first",
    )

    quality = {
        "input_rows": int(original_rows),
        "valid_rows": int(len(df)),
        "removed_rows": int(original_rows - len(df)),
        "duplicate_rows_removed": duplicate_count,
    }

    return df, quality


def _build_fold_metrics(df):
    records = []

    group_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "fold",
    ]

    for keys, group in df.groupby(group_columns):
        timeframe, horizon, model, fold = keys

        metrics = _calculate_metrics(group)

        records.append({
            "timeframe_minutes": timeframe,
            "horizon_minutes": horizon,
            "model": model,
            "fold": fold,
            **metrics,
        })

    return pd.DataFrame(records)


def _paired_comparison(fold_metrics):
    if fold_metrics.empty:
        return pd.DataFrame()

    index_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
    ]

    baseline = fold_metrics[
        fold_metrics["model"] == "BASELINE"
    ].copy()

    weighted = fold_metrics[
        fold_metrics["model"] == "CLASS_WEIGHTED"
    ].copy()

    metrics = [
        "observations",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]

    baseline = baseline[
        index_columns + metrics
    ].rename(columns={
        metric: f"{metric}_baseline"
        for metric in metrics
    })

    weighted = weighted[
        index_columns + metrics
    ].rename(columns={
        metric: f"{metric}_weighted"
        for metric in metrics
    })

    paired = baseline.merge(
        weighted,
        on=index_columns,
        how="inner",
        validate="one_to_one",
    )

    paired["sample_counts_match"] = (
        paired["observations_baseline"]
        == paired["observations_weighted"]
    )

    for metric in [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]:
        paired[f"{metric}_delta"] = (
            paired[f"{metric}_weighted"]
            - paired[f"{metric}_baseline"]
        )

    return paired.sort_values(index_columns).reset_index(
        drop=True
    )


def _uncertainty_analysis(paired):
    if paired.empty:
        return pd.DataFrame()

    records = []

    group_columns = [
        "timeframe_minutes",
        "horizon_minutes",
    ]

    for keys, group in paired.groupby(group_columns):
        timeframe, horizon = keys

        group = group[
            group["sample_counts_match"]
        ]

        record = {
            "timeframe_minutes": timeframe,
            "horizon_minutes": horizon,
            "paired_folds": int(len(group)),
        }

        for metric in [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
        ]:
            values = pd.to_numeric(
                group[f"{metric}_delta"],
                errors="coerce",
            ).dropna().to_numpy()

            if len(values) == 0:
                record[f"{metric}_delta_mean"] = np.nan
                record[f"{metric}_ci95_low"] = np.nan
                record[f"{metric}_ci95_high"] = np.nan
                continue

            mean_value = float(np.mean(values))

            if len(values) > 1:
                standard_error = float(
                    np.std(values, ddof=1) / np.sqrt(len(values))
                )
                margin = 1.96 * standard_error
            else:
                margin = np.nan

            record[f"{metric}_delta_mean"] = mean_value
            record[f"{metric}_ci95_low"] = (
                mean_value - margin
                if np.isfinite(margin)
                else np.nan
            )
            record[f"{metric}_ci95_high"] = (
                mean_value + margin
                if np.isfinite(margin)
                else np.nan
            )

        records.append(record)

    return pd.DataFrame(records)


def _temporal_analysis(fold_metrics):
    if fold_metrics.empty:
        return pd.DataFrame()

    records = []

    group_columns = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
    ]

    for keys, group in fold_metrics.groupby(group_columns):
        timeframe, horizon, model = keys

        group = group.sort_values("fold").copy()

        if len(group) < 2:
            continue

        split_position = max(1, len(group) // 2)

        early = group.iloc[:split_position]
        later = group.iloc[split_position:]

        if later.empty:
            continue

        records.append({
            "timeframe_minutes": timeframe,
            "horizon_minutes": horizon,
            "model": model,
            "early_folds": int(len(early)),
            "later_folds": int(len(later)),
            "early_balanced_accuracy": float(
                early["balanced_accuracy"].mean()
            ),
            "later_balanced_accuracy": float(
                later["balanced_accuracy"].mean()
            ),
            "balanced_accuracy_change": float(
                later["balanced_accuracy"].mean()
                - early["balanced_accuracy"].mean()
            ),
            "early_macro_f1": float(
                early["macro_f1"].mean()
            ),
            "later_macro_f1": float(
                later["macro_f1"].mean()
            ),
        })

    return pd.DataFrame(records)


def _baseline_reference(improvement_result):
    fold_details = improvement_result.get("fold_details")

    if not isinstance(fold_details, pd.DataFrame):
        return {
            "status": "NOT_AVAILABLE",
            "reason": "Fold details are not available.",
        }

    required = [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
        "train_majority_class",
    ]

    if not all(
        column in fold_details.columns
        for column in required
    ):
        return {
            "status": "NOT_AVAILABLE",
            "reason": (
                "Current model improvement output does not store "
                "the training-fold majority class. A valid "
                "majority-class benchmark cannot be calculated "
                "without that information."
            ),
        }

    return {
        "status": "AVAILABLE_FOR_NEXT_VALIDATION_STEP",
        "message": (
            "Training majority class is present. "
            "A fold-level benchmark can be added after verifying "
            "that it is identical for all model rows in each fold."
        ),
    }


def analyze_advanced_validation(improvement_result):
    """
    Phase 3.2 Advanced Validation.

    Research-only analysis:
    - paired BASELINE vs CLASS_WEIGHTED fold comparison
    - fold-level performance
    - descriptive temporal stability
    - fold-level uncertainty intervals
    - majority-class benchmark availability check

    This function does not establish a profitable trading edge.
    """

    df, quality = _prepare_predictions(improvement_result)

    if df.empty:
        return _empty_result(
            "No valid model predictions are available."
        )

    fold_metrics = _build_fold_metrics(df)

    paired = _paired_comparison(fold_metrics)

    uncertainty = _uncertainty_analysis(paired)

    temporal = _temporal_analysis(fold_metrics)

    baseline_reference = _baseline_reference(
        improvement_result
    )

    matched_folds = (
        int(paired["sample_counts_match"].sum())
        if not paired.empty
        else 0
    )

    total_pairs = int(len(paired))

    summary = {
        "prediction_rows": int(len(df)),
        "fold_groups": int(len(fold_metrics)),
        "paired_folds": total_pairs,
        "matched_sample_folds": matched_folds,
        "timeframes": sorted(
            df["timeframe_minutes"].unique().tolist()
        ),
        "horizons": sorted(
            df["horizon_minutes"].unique().tolist()
        ),
        "models": sorted(df["model"].unique().tolist()),
        "research_only": True,
    }

    if total_pairs == 0:
        status = "INSUFFICIENT_PAIRED_FOLDS"
    elif matched_folds != total_pairs:
        status = "WARNING_SAMPLE_MISMATCH"
    else:
        status = "ANALYSIS_COMPLETE"

    return {
        "status": status,
        "message": (
            "Descriptive validation completed. "
            "This is not proof of predictive edge or live readiness."
        ),
        "paired_comparison": paired,
        "fold_metrics": fold_metrics,
        "temporal_analysis": temporal,
        "uncertainty": uncertainty,
        "baseline_reference": baseline_reference,
        "data_quality": quality,
        "summary": summary,
    }
  

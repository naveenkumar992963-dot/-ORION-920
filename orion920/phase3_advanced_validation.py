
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
            "reason": message,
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

        denominator = 2 * tp + fp + fn
        scores.append(
            2 * tp / denominator if denominator else 0.0
        )

    return float(np.mean(scores))


def _balanced_accuracy(actual, predicted):
    recalls = []

    for label in VALID_CLASSES:
        mask = actual == label

        if mask.sum():
            recalls.append(
                float((predicted[mask] == label).mean())
            )

    return float(np.mean(recalls)) if recalls else np.nan


def _calculate_metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if len(actual) == 0:
        return {
            "observations": 0,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "macro_f1": np.nan,
        }

    return {
        "observations": int(len(actual)),
        "accuracy": float(np.mean(actual == predicted)),
        "balanced_accuracy": _balanced_accuracy(
            actual, predicted
        ),
        "macro_f1": _macro_f1(actual, predicted),
    }


def _prepare_predictions(improvement_result):
    if not isinstance(improvement_result, dict):
        raise TypeError("improvement_result must be a dictionary.")

    predictions = improvement_result.get("predictions")

    if not isinstance(predictions, pd.DataFrame):
        raise ValueError("Predictions DataFrame is unavailable.")

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = predictions.copy()
    original_rows = len(df)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce", utc=True
    ).dt.tz_convert("Asia/Kolkata")

    for col in ["outcome", "predicted_outcome", "model"]:
        df[col] = df[col].astype(str).str.upper().str.strip()

    for col in [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=[
            "timestamp",
            "timeframe_minutes",
            "horizon_minutes",
            "fold",
        ]
    ).copy()

    for col in [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
    ]:
        df[col] = df[col].astype(int)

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
        duplicate_keys, keep="first"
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

    keys = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "fold",
    ]

    for group_keys, group in df.groupby(keys):
        timeframe, horizon, model, fold = group_keys

        metrics = _calculate_metrics(
            group["outcome"].to_numpy(),
            group["predicted_outcome"].to_numpy(),
        )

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

    keys = [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
    ]

    metrics = [
        "observations",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]

    baseline = fold_metrics[
        fold_metrics["model"] == "BASELINE"
    ][keys + metrics].copy()

    weighted = fold_metrics[
        fold_metrics["model"] == "CLASS_WEIGHTED"
    ][keys + metrics].copy()

    baseline = baseline.rename(columns={
        col: f"{col}_baseline" for col in metrics
    })

    weighted = weighted.rename(columns={
        col: f"{col}_weighted" for col in metrics
    })

    paired = baseline.merge(
        weighted,
        on=keys,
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

    return paired.sort_values(keys).reset_index(drop=True)


def _uncertainty_analysis(paired):
    if paired.empty:
        return pd.DataFrame()

    records = []

    for keys, group in paired.groupby(
        ["timeframe_minutes", "horizon_minutes"]
    ):
        timeframe, horizon = keys

        group = group[group["sample_counts_match"]]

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

            mean = float(np.mean(values)) if len(values) else np.nan

            if len(values) > 1:
                se = float(
                    np.std(values, ddof=1) / np.sqrt(len(values))
                )
                margin = 1.96 * se
            else:
                margin = np.nan

            record[f"{metric}_delta_mean"] = mean
            record[f"{metric}_ci95_low"] = (
                mean - margin if np.isfinite(margin) else np.nan
            )
            record[f"{metric}_ci95_high"] = (
                mean + margin if np.isfinite(margin) else np.nan
            )

        records.append(record)

    return pd.DataFrame(records)


def _temporal_analysis(fold_metrics):
    if fold_metrics.empty:
        return pd.DataFrame()

    records = []

    keys = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
    ]

    for group_keys, group in fold_metrics.groupby(keys):
        timeframe, horizon, model = group_keys
        group = group.sort_values("fold")

        if len(group) < 2:
            continue

        split = max(1, len(group) // 2)
        early = group.iloc[:split]
        later = group.iloc[split:]

        if later.empty:
            continue

        records.append({
            "timeframe_minutes": timeframe,
            "horizon_minutes": horizon,
            "model": model,
            "early_folds": len(early),
            "later_folds": len(later),
            "early_balanced_accuracy": early[
                "balanced_accuracy"
            ].mean(),
            "later_balanced_accuracy": later[
                "balanced_accuracy"
            ].mean(),
            "balanced_accuracy_change": (
                later["balanced_accuracy"].mean()
                - early["balanced_accuracy"].mean()
            ),
            "early_macro_f1": early["macro_f1"].mean(),
            "later_macro_f1": later["macro_f1"].mean(),
        })

    return pd.DataFrame(records)


def _majority_class_benchmark(improvement_result, predictions):
    folds = improvement_result.get("fold_details")

    if not isinstance(folds, pd.DataFrame) or folds.empty:
        return {
            "status": "NOT_AVAILABLE",
            "reason": "Fold details are unavailable.",
        }

    required = [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
        "model",
        "train_majority_class",
    ]

    missing = [c for c in required if c not in folds.columns]

    if missing:
        return {
            "status": "NOT_AVAILABLE",
            "reason": f"Missing fold columns: {missing}",
        }

    details = folds.copy()

    details["train_majority_class"] = (
        details["train_majority_class"]
        .astype(str).str.upper().str.strip()
    )

    details["model"] = (
        details["model"].astype(str).str.upper().str.strip()
    )

    keys = [
        "timeframe_minutes",
        "horizon_minutes",
        "fold",
    ]

    # Verify that both model rows use the same training majority class.
    majority_records = []

    for group_keys, group in details.groupby(keys):
        classes = group["train_majority_class"].dropna().unique()

        if len(classes) != 1 or classes[0] not in VALID_CLASSES:
            continue

        if not set(VALID_MODELS).issubset(set(group["model"])):
            continue

        majority_records.append({
            "timeframe_minutes": group_keys[0],
            "horizon_minutes": group_keys[1],
            "fold": group_keys[2],
            "train_majority_class": classes[0],
        })

    majority_df = pd.DataFrame(majority_records)

    if majority_df.empty:
        return {
            "status": "NOT_AVAILABLE",
            "reason": (
                "Training majority class was inconsistent or "
                "missing across paired model folds."
            ),
        }

    # Use one model's actual test labels to avoid counting each
    # test observation twice.
    actual_df = predictions[
        predictions["model"] == "BASELINE"
    ][keys + ["timestamp", "outcome"]].copy()

    records = []

    for _, fold in majority_df.iterrows():
        mask = (
            (actual_df["timeframe_minutes"] == fold["timeframe_minutes"])
            & (actual_df["horizon_minutes"] == fold["horizon_minutes"])
            & (actual_df["fold"] == fold["fold"])
        )

        actual = actual_df.loc[mask, "outcome"].to_numpy()

        if len(actual) == 0:
            continue

        predicted = np.repeat(
            fold["train_majority_class"], len(actual)
        )

        metrics = _calculate_metrics(actual, predicted)

        records.append({
            "timeframe_minutes": int(fold["timeframe_minutes"]),
            "horizon_minutes": int(fold["horizon_minutes"]),
            "fold": int(fold["fold"]),
            "train_majority_class": fold["train_majority_class"],
            **metrics,
        })

    benchmark = pd.DataFrame(records)

    if benchmark.empty:
        return {
            "status": "NOT_AVAILABLE",
            "reason": "No matching test observations were found.",
        }

    aggregate = (
        benchmark.groupby(
            ["timeframe_minutes", "horizon_minutes"]
        )
        .agg(
            folds=("fold", "nunique"),
            observations=("observations", "sum"),
            accuracy=("accuracy", "mean"),
            balanced_accuracy=("balanced_accuracy", "mean"),
            macro_f1=("macro_f1", "mean"),
        )
        .reset_index()
    )

    return {
        "status": "AVAILABLE",
        "method": (
            "Each test fold is predicted using only the majority "
            "class calculated from that fold's training data."
        ),
        "fold_metrics": benchmark.to_dict(orient="records"),
        "aggregate_metrics": aggregate.to_dict(orient="records"),
    }


def analyze_advanced_validation(improvement_result):
    """
    Phase 3.2 advanced validation.
    Research-only; does not establish live trading readiness.
    """

    df, quality = _prepare_predictions(improvement_result)

    if df.empty:
        return _empty_result("No valid model predictions available.")

    fold_metrics = _build_fold_metrics(df)
    paired = _paired_comparison(fold_metrics)
    uncertainty = _uncertainty_analysis(paired)
    temporal = _temporal_analysis(fold_metrics)

    majority = _majority_class_benchmark(
        improvement_result, df
    )

    matched = (
        int(paired["sample_counts_match"].sum())
        if not paired.empty else 0
    )

    summary = {
        "prediction_rows": int(len(df)),
        "fold_groups": int(len(fold_metrics)),
        "paired_folds": int(len(paired)),
        "matched_sample_folds": matched,
        "timeframes": sorted(
            df["timeframe_minutes"].unique().tolist()
        ),
        "horizons": sorted(
            df["horizon_minutes"].unique().tolist()
        ),
        "models": sorted(df["model"].unique().tolist()),
        "research_only": True,
    }

    if paired.empty:
        status = "INSUFFICIENT_PAIRED_FOLDS"
    elif matched != len(paired):
        status = "WARNING_SAMPLE_MISMATCH"
    else:
        status = "ANALYSIS_COMPLETE"

    return {
        "status": status,
        "message": (
            "Descriptive validation completed. Results do not "
            "prove a profitable trading edge or live readiness."
        ),
        "paired_comparison": paired,
        "fold_metrics": fold_metrics,
        "temporal_analysis": temporal,
        "uncertainty": uncertainty,
        "baseline_reference": majority,
        "data_quality": quality,
        "summary": summary,
    }
    

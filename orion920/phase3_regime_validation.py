
"""
ORION-920
Phase 3.4: Regime-wise Model Performance Validation

Research-only validation.
Matches each out-of-sample prediction to the latest
market regime available at prediction time.
"""

import pandas as pd
import numpy as np


CLASSES = ["DOWN", "FLAT", "UP"]

REGIMES = [
    "TRENDING",
    "SIDEWAYS",
    "HIGH_VOLATILITY",
    "LOW_VOLATILITY",
]


def _normalize_time(series):
    return pd.to_datetime(
        series,
        errors="coerce",
        utc=True,
    ).dt.tz_convert("Asia/Kolkata")


def _prepare_predictions(improvement_result):
    predictions = improvement_result.get("predictions")

    if predictions is None or predictions.empty:
        raise ValueError("No model predictions available.")

    required = [
        "timestamp",
        "prediction_time",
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
        raise ValueError(
            f"Prediction columns missing: {missing}"
        )

    data = predictions.copy()

    data["timestamp"] = _normalize_time(
        data["timestamp"]
    )

    data["prediction_time"] = _normalize_time(
        data["prediction_time"]
    )

    data["timeframe_minutes"] = pd.to_numeric(
        data["timeframe_minutes"],
        errors="coerce",
    )

    data["horizon_minutes"] = pd.to_numeric(
        data["horizon_minutes"],
        errors="coerce",
    )

    data["fold"] = pd.to_numeric(
        data["fold"],
        errors="coerce",
    )

    data["outcome"] = (
        data["outcome"].astype(str).str.upper()
    )

    data["predicted_outcome"] = (
        data["predicted_outcome"].astype(str).str.upper()
    )

    data["model"] = (
        data["model"].astype(str).str.upper()
    )

    data = data.dropna(
        subset=[
            "timestamp",
            "prediction_time",
            "timeframe_minutes",
            "horizon_minutes",
            "fold",
        ]
    )

    data = data[
        data["outcome"].isin(CLASSES)
        & data["predicted_outcome"].isin(CLASSES)
        & data["model"].isin(
            ["BASELINE", "CLASS_WEIGHTED"]
        )
        & (data["prediction_time"] >= data["timestamp"])
    ].copy()

    data["_session_date"] = (
        data["prediction_time"].dt.date
    )

    if data.empty:
        raise ValueError(
            "No valid out-of-sample predictions found."
        )

    return data


def _prepare_regimes(regime_result):
    if regime_result is None:
        raise ValueError("Regime result is missing.")

    regimes = regime_result.get("data")

    if regimes is None or regimes.empty:
        raise ValueError("No market regime data available.")

    required = [
        "timestamp",
        "market_regime",
    ]

    missing = [
        col for col in required
        if col not in regimes.columns
    ]

    if missing:
        raise ValueError(
            f"Regime columns missing: {missing}"
        )

    data = regimes[required].copy()

    data["timestamp"] = _normalize_time(
        data["timestamp"]
    )

    data["market_regime"] = (
        data["market_regime"].astype(str).str.upper()
    )

    data = data.dropna(
        subset=["timestamp"]
    )

    data = data[
        data["market_regime"].isin(REGIMES)
    ].copy()

    # A 1-minute candle's OHLC is available only
    # after that candle has completed.
    data["regime_available_at"] = (
        data["timestamp"]
        + pd.Timedelta(minutes=1)
    )

    data["_session_date"] = (
        data["regime_available_at"].dt.date
    )

    data = data.drop_duplicates(
        subset=["regime_available_at"],
        keep="last",
    )

    if data.empty:
        raise ValueError(
            "No valid classified regimes found."
        )

    return data[
        [
            "regime_available_at",
            "_session_date",
            "market_regime",
        ]
    ].sort_values(
        "regime_available_at"
    )


def _match_predictions_to_regimes(
    predictions,
    regimes,
):
    left = predictions.sort_values(
        "prediction_time"
    ).copy()

    right = regimes.sort_values(
        "regime_available_at"
    ).copy()

    matched = pd.merge_asof(
        left,
        right,
        left_on="prediction_time",
        right_on="regime_available_at",
        by="_session_date",
        direction="backward",
        allow_exact_matches=True,
    )

    matched["regime_match"] = (
        matched["market_regime"].notna()
    )

    return matched


def _calculate_metrics(group):
    actual = group["outcome"].to_numpy()
    predicted = group["predicted_outcome"].to_numpy()

    total = len(group)

    accuracy = float(
        np.mean(actual == predicted)
    ) if total else np.nan

    recalls = []
    f1_scores = []

    for label in CLASSES:
        tp = int(
            np.sum(
                (actual == label)
                & (predicted == label)
            )
        )

        fp = int(
            np.sum(
                (actual != label)
                & (predicted == label)
            )
        )

        fn = int(
            np.sum(
                (actual == label)
                & (predicted != label)
            )
        )

        support = int(
            np.sum(actual == label)
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "observations": total,
        "accuracy": accuracy,
        "balanced_accuracy": float(
            np.mean(recalls)
        ),
        "macro_f1": float(
            np.mean(f1_scores)
        ),
    }


def _build_performance_tables(matched):
    valid = matched[
        matched["regime_match"]
    ].copy()

    if valid.empty:
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
        )

    grouping = [
        "timeframe_minutes",
        "horizon_minutes",
        "model",
        "market_regime",
    ]

    summary_rows = []

    for keys, group in valid.groupby(
        grouping,
        dropna=False,
    ):
        row = dict(zip(grouping, keys))
        row.update(_calculate_metrics(group))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    fold_grouping = grouping + ["fold"]

    fold_rows = []

    for keys, group in valid.groupby(
        fold_grouping,
        dropna=False,
    ):
        row = dict(zip(fold_grouping, keys))
        row.update(_calculate_metrics(group))
        fold_rows.append(row)

    fold_metrics = pd.DataFrame(fold_rows)

    class_rows = []

    for keys, group in valid.groupby(
        grouping,
        dropna=False,
    ):
        base = dict(zip(grouping, keys))

        for label in CLASSES:
            actual = group["outcome"]
            predicted = group["predicted_outcome"]

            tp = int(
                ((actual == label) & (predicted == label)).sum()
            )

            fp = int(
                ((actual != label) & (predicted == label)).sum()
            )

            fn = int(
                ((actual == label) & (predicted != label)).sum()
            )

            support = int(
                (actual == label).sum()
            )

            precision = (
                tp / (tp + fp)
                if tp + fp > 0
                else 0.0
            )

            recall = (
                tp / (tp + fn)
                if tp + fn > 0
                else 0.0
            )

            class_rows.append({
                **base,
                "class": label,
                "support": support,
                "precision": precision,
                "recall": recall,
            })

    class_metrics = pd.DataFrame(class_rows)

    return summary, fold_metrics, class_metrics


def analyze_regime_performance(
    improvement_result,
    regime_result,
):
    """
    Compare out-of-sample model performance by market regime.
    """

    try:
        predictions = _prepare_predictions(
            improvement_result
        )

        regimes = _prepare_regimes(
            regime_result
        )

        matched = _match_predictions_to_regimes(
            predictions,
            regimes,
        )

        summary, fold_metrics, class_metrics = (
            _build_performance_tables(matched)
        )

        matched_rows = int(
            matched["regime_match"].sum()
        )

        unmatched_rows = (
            len(matched) - matched_rows
        )

        quality = {
            "input_prediction_rows": int(
                len(predictions)
            ),
            "matched_prediction_rows": matched_rows,
            "unmatched_prediction_rows": int(
                unmatched_rows
            ),
            "match_percentage": (
                matched_rows / len(matched) * 100
                if len(matched) > 0
                else 0.0
            ),
            "future_regime_data_used": False,
            "matching_method": (
                "Latest 1-minute regime available "
                "at or before prediction_time"
            ),
            "research_only": True,
        }

        return {
            "status": "REGIME_VALIDATION_COMPLETED",
            "message": (
                "Out-of-sample model performance "
                "grouped by market regime."
            ),
            "summary": summary,
            "fold_metrics": fold_metrics,
            "class_metrics": class_metrics,
            "matched_data": matched,
            "quality": quality,
        }

    except Exception as exc:
        return {
            "status": "REGIME_VALIDATION_FAILED",
            "message": str(exc),
            "summary": pd.DataFrame(),
            "fold_metrics": pd.DataFrame(),
            "class_metrics": pd.DataFrame(),
            "matched_data": pd.DataFrame(),
            "quality": {
                "error": str(exc),
            },
  }
      

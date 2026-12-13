
from __future__ import annotations

import numpy as np
import pandas as pd


# =========================================================
# ORION-920 | PHASE 2.4
# SIGNAL FEATURE RESEARCH & VALIDATION
# Research only - no live trading signals
# =========================================================

TIMEFRAMES = [1, 3, 5]
HORIZONS = [5, 10, 15]

RESEARCH_FEATURES = [
    "return_1m",
    "return_3m",
    "return_5m",
    "momentum_5",
    "momentum_15",
    "sma_5",
    "sma_15",
    "sma_30",
    "realized_vol_5",
    "realized_vol_15",
    "vwap_deviation",
    "volume_z20",
]

REQUIRED_OUTCOME_COLUMNS = [
    "timestamp",
    "timeframe_minutes",
    "horizon_minutes",
    "outcome",
    "future_points",
]


def _clean_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize timestamps to Asia/Kolkata."""

    data = df.copy()

    if "timestamp" not in data.columns:
        raise ValueError("Missing timestamp column.")

    timestamps = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize(
            "Asia/Kolkata"
        )
    else:
        timestamps = timestamps.dt.tz_convert(
            "Asia/Kolkata"
        )

    data["timestamp"] = timestamps

    data = data.dropna(
        subset=["timestamp"]
    )

    return data


def prepare_feature_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean feature-engine output."""

    if df is None or df.empty:
        return pd.DataFrame()

    data = _clean_timestamps(df)

    data = data.sort_values(
        "timestamp"
    )

    data = data.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    )

    for column in RESEARCH_FEATURES:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    return data.reset_index(drop=True)


def prepare_outcome_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean historical backtest outcomes."""

    if df is None or df.empty:
        return pd.DataFrame()

    missing = [
        column
        for column in REQUIRED_OUTCOME_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing outcome columns: {missing}"
        )

    data = _clean_timestamps(df)

    data["timeframe_minutes"] = pd.to_numeric(
        data["timeframe_minutes"],
        errors="coerce"
    )

    data["horizon_minutes"] = pd.to_numeric(
        data["horizon_minutes"],
        errors="coerce"
    )

    data["future_points"] = pd.to_numeric(
        data["future_points"],
        errors="coerce"
    )

    data["outcome"] = (
        data["outcome"]
        .astype(str)
        .str.upper()
    )

    data = data[
        data["timeframe_minutes"].isin(TIMEFRAMES)
        & data["horizon_minutes"].isin(HORIZONS)
        & data["outcome"].isin(["UP", "DOWN", "FLAT"])
    ].copy()

    data = data.dropna(
        subset=[
            "timestamp",
            "timeframe_minutes",
            "horizon_minutes",
            "future_points",
        ]
    )

    return data.reset_index(drop=True)


def _feature_bucket(series: pd.Series) -> pd.Series:
    """
    Create descriptive feature groups.
    These are exploratory buckets, not trading signals.
    """

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    result = pd.Series(
        index=series.index,
        dtype="object"
    )

    valid = values.dropna()

    if len(valid) < 3:
        return result

    unique_count = valid.nunique()

    if unique_count < 3:
        result.loc[valid.index] = (
            valid.astype(str)
        )
        return result

    try:
        buckets = pd.qcut(
            valid,
            q=3,
            labels=[
                "LOW",
                "MIDDLE",
                "HIGH"
            ],
            duplicates="drop"
        )

        result.loc[valid.index] = (
            buckets.astype(str)
        )

    except (ValueError, TypeError):
        result.loc[valid.index] = "UNCLASSIFIED"

    return result


def build_feature_outcome_dataset(
    feature_frames: dict,
    outcomes: pd.DataFrame
) -> pd.DataFrame:
    """
    Join timeframe-specific features with future outcomes.

    feature_frames example:
    {
        1: features_1m,
        3: features_3m,
        5: features_5m
    }

    Matching uses exact candle timestamps.
    """

    clean_outcomes = prepare_outcome_data(
        outcomes
    )

    if clean_outcomes.empty:
        return pd.DataFrame()

    joined_frames = []

    for timeframe in TIMEFRAMES:

        feature_df = feature_frames.get(
            timeframe
        )

        if feature_df is None or feature_df.empty:
            continue

        features = prepare_feature_data(
            feature_df
        )

        if features.empty:
            continue

        available_features = [
            column
            for column in RESEARCH_FEATURES
            if column in features.columns
        ]

        if not available_features:
            continue

        selected = features[
            ["timestamp"] + available_features
        ].copy()

        timeframe_outcomes = clean_outcomes[
            clean_outcomes["timeframe_minutes"]
            == timeframe
        ].copy()

        if timeframe_outcomes.empty:
            continue

        merged = timeframe_outcomes.merge(
            selected,
            on="timestamp",
            how="inner",
            validate="many_to_one"
        )

        if not merged.empty:
            joined_frames.append(merged)

    if not joined_frames:
        return pd.DataFrame()

    return pd.concat(
        joined_frames,
        ignore_index=True
    )


def analyze_signal_features(
    feature_frames: dict,
    outcomes: pd.DataFrame,
    min_observations: int = 30
) -> pd.DataFrame:
    """
    Measure historical outcomes across feature buckets.

    This is descriptive research only.
    It does not calculate predictive probabilities.
    """

    dataset = build_feature_outcome_dataset(
        feature_frames,
        outcomes
    )

    if dataset.empty:
        return pd.DataFrame()

    results = []

    for timeframe in TIMEFRAMES:

        timeframe_data = dataset[
            dataset["timeframe_minutes"]
            == timeframe
        ].copy()

        if timeframe_data.empty:
            continue

        for horizon in HORIZONS:

            horizon_data = timeframe_data[
                timeframe_data["horizon_minutes"]
                == horizon
            ].copy()

            if horizon_data.empty:
                continue

            for feature in RESEARCH_FEATURES:

                if feature not in horizon_data.columns:
                    continue

                working = horizon_data[
                    [
                        "outcome",
                        "future_points",
                        feature,
                    ]
                ].copy()

                working = working.dropna(
                    subset=[feature, "future_points"]
                )

                if len(working) < min_observations:
                    continue

                working["feature_bucket"] = (
                    _feature_bucket(
                        working[feature]
                    )
                )

                working = working.dropna(
                    subset=["feature_bucket"]
                )

                if working.empty:
                    continue

                grouped = working.groupby(
                    "feature_bucket",
                    observed=True
                )

                for bucket, group in grouped:

                    count = len(group)

                    if count < min_observations:
                        continue

                    up_count = int(
                        (group["outcome"] == "UP").sum()
                    )

                    down_count = int(
                        (group["outcome"] == "DOWN").sum()
                    )

                    flat_count = int(
                        (group["outcome"] == "FLAT").sum()
                    )

                    results.append({
                        "timeframe_minutes": timeframe,
                        "horizon_minutes": horizon,
                        "feature": feature,
                        "feature_bucket": str(bucket),
                        "observations": count,
                        "up_count": up_count,
                        "down_count": down_count,
                        "flat_count": flat_count,
                        "up_percentage": (
                            up_count / count * 100
                        ),
                        "down_percentage": (
                            down_count / count * 100
                        ),
                        "flat_percentage": (
                            flat_count / count * 100
                        ),
                        "average_future_points": (
                            group["future_points"].mean()
                        ),
                        "median_future_points": (
                            group["future_points"].median()
                        ),
                    })

    if not results:
        return pd.DataFrame()

    return (
        pd.DataFrame(results)
        .sort_values(
            [
                "timeframe_minutes",
                "horizon_minutes",
                "feature",
                "feature_bucket",
            ]
        )
        .reset_index(drop=True)
    )


def feature_research_summary(
    research_results: pd.DataFrame
) -> pd.DataFrame:
    """Create a compact feature research summary."""

    if research_results is None or research_results.empty:
        return pd.DataFrame()

    summary = (
        research_results.groupby(
            [
                "timeframe_minutes",
                "horizon_minutes",
                "feature",
            ],
            as_index=False
        )
        .agg(
            total_observations=(
                "observations",
                "sum"
            ),
            average_up_percentage=(
                "up_percentage",
                "mean"
            ),
            average_down_percentage=(
                "down_percentage",
                "mean"
            ),
            average_future_points=(
                "average_future_points",
                "mean"
            ),
        )
    )

    return summary


def research_status() -> dict:
    """Report the current research module status."""

    return {
        "phase": "2.4",
        "module": "Signal Feature Research",
        "timeframes": TIMEFRAMES,
        "horizons": HORIZONS,
        "features": RESEARCH_FEATURES,
        "research_only": True,
        "live_signals_enabled": False,
        "automated_execution_enabled": False,
        "probabilities_calibrated": False,
              }
  


from __future__ import annotations

import numpy as np
import pandas as pd


# =========================================================
# ORION-920 | PHASE 3.1
# FEATURE & TARGET ALIGNMENT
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


def _clean_timestamps(df):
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

    return data.dropna(
        subset=["timestamp"]
    )


def prepare_feature_data(df, timeframe):
    """Validate timeframe-specific feature data."""

    if df is None or df.empty:
        return pd.DataFrame()

    if timeframe not in TIMEFRAMES:
        raise ValueError("Unsupported feature timeframe.")

    data = _clean_timestamps(df)

    if "feature_available_at" not in data.columns:
        raise ValueError(
            "feature_available_at missing. "
            "Update phase2_research.py first."
        )

    available = pd.to_datetime(
        data["feature_available_at"],
        errors="coerce"
    )

    if available.dt.tz is None:
        available = available.dt.tz_localize(
            "Asia/Kolkata"
        )
    else:
        available = available.dt.tz_convert(
            "Asia/Kolkata"
        )

    data["feature_available_at"] = available

    data = data.dropna(
        subset=[
            "timestamp",
            "feature_available_at"
        ]
    ).copy()

    expected_available = (
        data["timestamp"]
        + pd.Timedelta(minutes=timeframe)
    )

    mismatch = (
        data["feature_available_at"]
        != expected_available
    )

    if mismatch.any():
        raise ValueError(
            f"{timeframe}m feature availability mismatch: "
            f"{int(mismatch.sum())} rows."
        )

    data = data.sort_values(
        "timestamp"
    )

    if data["timestamp"].duplicated().any():
        raise ValueError(
            f"Duplicate {timeframe}m feature timestamps found."
        )

    for column in RESEARCH_FEATURES:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    return data.reset_index(drop=True)


def prepare_outcome_data(df):
    """Clean and validate future outcome data."""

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

    for column in [
        "timeframe_minutes",
        "horizon_minutes",
        "future_points",
    ]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data["outcome"] = (
        data["outcome"]
        .astype(str)
        .str.upper()
    )

    data = data.dropna(
        subset=[
            "timestamp",
            "timeframe_minutes",
            "horizon_minutes",
            "future_points",
        ]
    )

    data = data[
        data["timeframe_minutes"].isin(TIMEFRAMES)
        & data["horizon_minutes"].isin(HORIZONS)
        & data["outcome"].isin(
            ["UP", "DOWN", "FLAT"]
        )
    ].copy()

    data["timeframe_minutes"] = (
        data["timeframe_minutes"].astype(int)
    )

    data["horizon_minutes"] = (
        data["horizon_minutes"].astype(int)
    )

    return data.reset_index(drop=True)


def _feature_bucket(series):
    """Create descriptive research buckets."""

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

    if valid.nunique() < 3:
        result.loc[valid.index] = (
            valid.astype(str)
        )
        return result

    try:
        buckets = pd.qcut(
            valid,
            q=3,
            labels=["LOW", "MIDDLE", "HIGH"],
            duplicates="drop"
        )

        result.loc[valid.index] = (
            buckets.astype(str)
        )

    except (ValueError, TypeError):
        result.loc[valid.index] = "UNCLASSIFIED"

    return result


def build_feature_outcome_dataset(
    feature_frames,
    outcomes
):
    """
    Join features and outcomes using exact candle timestamps.

    feature_available_at records when the completed
    candle's features became available.

    It does not represent an executable order timestamp.
    """

    if not isinstance(feature_frames, dict):
        raise TypeError(
            "feature_frames must be a timeframe dictionary."
        )

    clean_outcomes = prepare_outcome_data(
        outcomes
    )

    if clean_outcomes.empty:
        return pd.DataFrame()

    joined_frames = []

    for timeframe in TIMEFRAMES:

        feature_df = feature_frames.get(timeframe)

        if feature_df is None or feature_df.empty:
            continue

        features = prepare_feature_data(
            feature_df,
            timeframe
        )

        available_features = [
            column
            for column in RESEARCH_FEATURES
            if column in features.columns
        ]

        if not available_features:
            continue

        selected = features[
            [
                "timestamp",
                "feature_available_at",
            ] + available_features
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

            if (
                merged["feature_available_at"]
                <= merged["timestamp"]
            ).any():
                raise ValueError(
                    "Feature availability must be after "
                    "the candle start timestamp."
                )

            merged["feature_timeframe_minutes"] = (
                timeframe
            )

            joined_frames.append(merged)

    if not joined_frames:
        return pd.DataFrame()

    result = pd.concat(
        joined_frames,
        ignore_index=True
    )

    return result.sort_values(
        [
            "timestamp",
            "timeframe_minutes",
            "horizon_minutes",
        ]
    ).reset_index(drop=True)


def analyze_signal_features(
    feature_frames,
    outcomes,
    min_observations=30
):
    """Descriptive feature research only."""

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
        ]

        for horizon in HORIZONS:

            horizon_data = timeframe_data[
                timeframe_data["horizon_minutes"]
                == horizon
            ]

            for feature in RESEARCH_FEATURES:

                if feature not in horizon_data.columns:
                    continue

                working = horizon_data[
                    [
                        "outcome",
                        "future_points",
                        feature,
                    ]
                ].dropna(
                    subset=[feature, "future_points"]
                ).copy()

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

                for bucket, group in working.groupby(
                    "feature_bucket",
                    observed=True
                ):

                    count = len(group)

                    if count < min_observations:
                        continue

                    up = int(
                        (group["outcome"] == "UP").sum()
                    )

                    down = int(
                        (group["outcome"] == "DOWN").sum()
                    )

                    flat = int(
                        (group["outcome"] == "FLAT").sum()
                    )

                    results.append({
                        "timeframe_minutes": timeframe,
                        "horizon_minutes": horizon,
                        "feature": feature,
                        "feature_bucket": str(bucket),
                        "observations": count,
                        "up_count": up,
                        "down_count": down,
                        "flat_count": flat,
                        "up_percentage": up / count * 100,
                        "down_percentage": down / count * 100,
                        "flat_percentage": flat / count * 100,
                        "average_future_points": (
                            group["future_points"].mean()
                        ),
                        "median_future_points": (
                            group["future_points"].median()
                        ),
                    })

    return pd.DataFrame(results)


def feature_research_summary(research_results):
    """Create compact descriptive summary."""

    if research_results is None or research_results.empty:
        return pd.DataFrame()

    return (
        research_results.groupby(
            [
                "timeframe_minutes",
                "horizon_minutes",
                "feature",
            ],
            as_index=False
        )
        .agg(
            total_observations=("observations", "sum"),
            average_up_percentage=("up_percentage", "mean"),
            average_down_percentage=("down_percentage", "mean"),
            average_future_points=(
                "average_future_points",
                "mean"
            ),
        )
    )


def research_status():
    return {
        "phase": "3.1",
        "module": "Feature and Target Alignment",
        "timeframes": TIMEFRAMES,
        "horizons": HORIZONS,
        "features": RESEARCH_FEATURES,
        "feature_availability_tracked": True,
        "research_only": True,
        "live_signals_enabled": False,
        "automated_execution_enabled": False,
        "probabilities_calibrated": False,
    }
    

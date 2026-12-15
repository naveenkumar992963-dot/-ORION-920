
"""
ORION-920
Phase 3.4: Market Regime Detection

Research-only module.
Detects:
- TRENDING
- SIDEWAYS
- HIGH_VOLATILITY
- LOW_VOLATILITY

Uses 1-minute OHLC candles.
All volatility thresholds use past observations only.
"""

import pandas as pd
import numpy as np


REGIME_NAMES = [
    "TRENDING",
    "SIDEWAYS",
    "HIGH_VOLATILITY",
    "LOW_VOLATILITY",
]


def _prepare_regime_data(df):
    if df is None or df.empty:
        raise ValueError("Input candle data is empty.")

    required = ["timestamp", "open", "high", "low", "close"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = df[required].copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce",
        utc=True,
    ).dt.tz_convert("Asia/Kolkata")

    for col in ["open", "high", "low", "close"]:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

    data = data.dropna(
        subset=required
    )

    data = data.sort_values("timestamp")

    data = data.drop_duplicates(
        subset=["timestamp"],
        keep="last",
    )

    valid_ohlc = (
        (data["open"] > 0)
        & (data["high"] > 0)
        & (data["low"] > 0)
        & (data["close"] > 0)
        & (data["high"] >= data["low"])
        & (data["high"] >= data["open"])
        & (data["high"] >= data["close"])
        & (data["low"] <= data["open"])
        & (data["low"] <= data["close"])
    )

    data = data.loc[valid_ohlc].copy()

    data["_session_date"] = (
        data["timestamp"].dt.date
    )

    weekdays = data["timestamp"].dt.weekday < 5

    minutes = (
        data["timestamp"].dt.hour * 60
        + data["timestamp"].dt.minute
    )

    session_filter = (
        (minutes >= 9 * 60 + 15)
        & (minutes <= 15 * 60 + 29)
    )

    data = data.loc[
        weekdays & session_filter
    ].copy()

    data = data.reset_index(drop=True)

    if data.empty:
        raise ValueError(
            "No valid regular-session candles found."
        )

    return data


def _calculate_session_features(data):
    data = data.copy()

    grouped_close = data.groupby(
        "_session_date"
    )["close"]

    data["return_1m"] = grouped_close.pct_change()

    data["realized_vol_20"] = (
        data.groupby("_session_date")["return_1m"]
        .transform(
            lambda s: s.rolling(
                window=20,
                min_periods=10,
            ).std()
        )
    )

    data["_close_20_bars_ago"] = (
        grouped_close.shift(20)
    )

    data["_absolute_change"] = (
        data.groupby("_session_date")["close"]
        .diff()
        .abs()
    )

    data["_path_20"] = (
        data.groupby("_session_date")["_absolute_change"]
        .transform(
            lambda s: s.rolling(
                window=20,
                min_periods=20,
            ).sum()
        )
    )

    data["efficiency_ratio_20"] = (
        (
            data["close"]
            - data["_close_20_bars_ago"]
        ).abs()
        / data["_path_20"].replace(0, np.nan)
    )

    data["efficiency_ratio_20"] = (
        data["efficiency_ratio_20"].clip(0, 1)
    )

    return data


def _classify_regimes(data):
    data = data.copy()

    # Thresholds are shifted by one row.
    # Current/future observations cannot set their own threshold.
    data["volatility_low_threshold"] = (
        data["realized_vol_20"]
        .rolling(
            window=390,
            min_periods=100,
        )
        .quantile(0.20)
        .shift(1)
    )

    data["volatility_high_threshold"] = (
        data["realized_vol_20"]
        .rolling(
            window=390,
            min_periods=100,
        )
        .quantile(0.80)
        .shift(1)
    )

    data["market_regime"] = "UNCLASSIFIED"

    valid_vol = data["realized_vol_20"].notna()

    high_vol = (
        valid_vol
        & data["volatility_high_threshold"].notna()
        & (
            data["realized_vol_20"]
            > data["volatility_high_threshold"]
        )
    )

    low_vol = (
        valid_vol
        & data["volatility_low_threshold"].notna()
        & (
            data["realized_vol_20"]
            < data["volatility_low_threshold"]
        )
    )

    data.loc[high_vol, "market_regime"] = (
        "HIGH_VOLATILITY"
    )

    data.loc[low_vol, "market_regime"] = (
        "LOW_VOLATILITY"
    )

    remaining = (
        valid_vol
        & ~high_vol
        & ~low_vol
        & data["efficiency_ratio_20"].notna()
    )

    trending = (
        remaining
        & (data["efficiency_ratio_20"] >= 0.35)
    )

    sideways = (
        remaining
        & (data["efficiency_ratio_20"] < 0.35)
    )

    data.loc[trending, "market_regime"] = "TRENDING"
    data.loc[sideways, "market_regime"] = "SIDEWAYS"

    return data


def _build_regime_summary(data):
    classified = data[
        data["market_regime"].isin(REGIME_NAMES)
    ].copy()

    if classified.empty:
        return pd.DataFrame(
            columns=[
                "market_regime",
                "observations",
                "percentage",
                "average_volatility",
                "average_efficiency_ratio",
            ]
        )

    summary = (
        classified.groupby("market_regime")
        .agg(
            observations=("timestamp", "count"),
            average_volatility=("realized_vol_20", "mean"),
            average_efficiency_ratio=(
                "efficiency_ratio_20",
                "mean",
            ),
        )
        .reset_index()
    )

    total = summary["observations"].sum()

    summary["percentage"] = (
        summary["observations"] / total * 100
    )

    return summary.sort_values(
        "observations",
        ascending=False,
    ).reset_index(drop=True)


def analyze_market_regimes(df):
    """
    Main public function.

    Input:
        DataFrame containing timestamp, open, high, low, close.

    Output:
        Dictionary containing status, classified data,
        regime summary and quality information.
    """

    input_rows = 0 if df is None else len(df)

    try:
        prepared = _prepare_regime_data(df)

        featured = _calculate_session_features(
            prepared
        )

        classified = _classify_regimes(
            featured
        )

        summary = _build_regime_summary(
            classified
        )

        classified_rows = int(
            classified["market_regime"].isin(
                REGIME_NAMES
            ).sum()
        )

        unclassified_rows = (
            len(classified) - classified_rows
        )

        quality = {
            "input_rows": int(input_rows),
            "valid_market_rows": int(len(classified)),
            "classified_rows": classified_rows,
            "unclassified_rows": int(unclassified_rows),
            "duplicate_timestamps_removed": int(
                input_rows - len(prepared)
            ),
            "future_data_used_for_thresholds": False,
            "threshold_method": (
                "Rolling 390 observations, "
                "20th/80th percentiles, shifted by one row"
            ),
            "trend_method": (
                "20-bar efficiency ratio; threshold 0.35"
            ),
        }

        return {
            "status": "REGIME_ANALYSIS_COMPLETED",
            "message": (
                "Market regime detection completed. "
                "Results are research-only."
            ),
            "data": classified,
            "summary": summary,
            "quality": quality,
        }

    except Exception as exc:
        return {
            "status": "REGIME_ANALYSIS_FAILED",
            "message": str(exc),
            "data": pd.DataFrame(),
            "summary": pd.DataFrame(),
            "quality": {
                "input_rows": int(input_rows),
                "error": str(exc),
            },
  }
      

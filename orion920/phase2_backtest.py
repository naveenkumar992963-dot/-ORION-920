
import pandas as pd
import numpy as np


# =====================================================
# ORION-920 | PHASE 2.3
# HISTORICAL BACKTEST OUTCOME ENGINE
# =====================================================

TIMEFRAMES = [1, 3, 5]
HORIZONS = [5, 10, 15]
MARKET_TIMEZONE = "Asia/Kolkata"


def prepare_backtest_data(df):
    """Clean and standardize historical OHLC data."""

    required = [
        "timestamp",
        "open",
        "high",
        "low",
        "close"
    ]

    if df is None or df.empty:
        return pd.DataFrame()

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = df.copy()

    timestamps = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize(
            MARKET_TIMEZONE
        )
    else:
        timestamps = timestamps.dt.tz_convert(
            MARKET_TIMEZONE
        )

    data["timestamp"] = timestamps

    for col in ["open", "high", "low", "close"]:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(
        subset=required
    )

    valid = (
        (data["open"] > 0)
        & (data["high"] >= data["low"])
        & (data["high"] >= data["open"])
        & (data["high"] >= data["close"])
        & (data["low"] <= data["open"])
        & (data["low"] <= data["close"])
    )

    data = data.loc[valid].copy()

    data = data.sort_values(
        "timestamp"
    )

    data = data.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    )

    data["session_date"] = (
        data["timestamp"].dt.date
    )

    return data.reset_index(drop=True)


def resample_for_backtest(df, minutes):
    """Build complete intraday candles."""

    if minutes not in TIMEFRAMES:
        raise ValueError(
            "Unsupported timeframe"
        )

    data = prepare_backtest_data(df)

    if data.empty:
        return pd.DataFrame()

    frames = []

    for session_date, day in data.groupby(
        "session_date",
        sort=True
    ):

        day = day.set_index("timestamp")

        rule = f"{minutes}min"

        candles = day.resample(
            rule,
            origin="start_day",
            offset="15min",
            label="left",
            closed="left"
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last"
        })

        counts = day["close"].resample(
            rule,
            origin="start_day",
            offset="15min",
            label="left",
            closed="left"
        ).count()

        candles = candles.loc[
            counts == minutes
        ]

        candles = candles.dropna(
            subset=[
                "open",
                "high",
                "low",
                "close"
            ]
        )

        if not candles.empty:
            frames.append(
                candles.reset_index()
            )

    if not frames:
        return pd.DataFrame()

    result = pd.concat(
        frames,
        ignore_index=True
    )

    result["session_date"] = (
        result["timestamp"].dt.date
    )

    return result.sort_values(
        "timestamp"
    ).reset_index(drop=True)


def calculate_future_outcomes(df):
    """
    Measure future movement after each candle closes.

    Example:
    5-minute candle starting 09:15 closes at 09:20.
    A 5-minute horizon targets 09:25.

    Future prices are looked up exactly.
    Cross-session outcomes are excluded.
    """

    data = prepare_backtest_data(df)

    if data.empty:
        return pd.DataFrame()

    output_frames = []

    for timeframe in TIMEFRAMES:

        candles = resample_for_backtest(
            data,
            timeframe
        )

        if candles.empty:
            continue

        # Exact timestamp-to-close lookup.
        close_lookup = data.set_index(
            "timestamp"
        )["close"]

        for horizon in HORIZONS:

            result = candles[
                [
                    "timestamp",
                    "session_date",
                    "open",
                    "high",
                    "low",
                    "close"
                ]
            ].copy()

            # Candle start + candle duration + future horizon.
            future_times = (
                result["timestamp"]
                + pd.Timedelta(
                    minutes=timeframe + horizon - 1
                )
            )

            future_dates = future_times.dt.date

            same_day = (
                future_dates.to_numpy()
                == result["session_date"].to_numpy()
            )

            future_prices = close_lookup.reindex(
                pd.DatetimeIndex(future_times)
            )

            available = (
                same_day
                & future_prices.notna().to_numpy()
            )

            result["timeframe_minutes"] = timeframe
            result["horizon_minutes"] = horizon
            result["future_timestamp"] = future_times
            result["future_close"] = future_prices.to_numpy()

            result["future_points"] = (
                result["future_close"]
                - result["close"]
            )

            result["future_return"] = (
                result["future_close"]
                / result["close"]
                - 1
            )

            result["outcome"] = np.select(
                [
                    result["future_points"] > 0,
                    result["future_points"] < 0
                ],
                [
                    "UP",
                    "DOWN"
                ],
                default="FLAT"
            )

            result.loc[
                ~available,
                [
                    "future_timestamp",
                    "future_close",
                    "future_points",
                    "future_return"
                ]
            ] = np.nan

            result.loc[
                ~available,
                "outcome"
            ] = "UNAVAILABLE"

            output_frames.append(result)

    if not output_frames:
        return pd.DataFrame()

    return pd.concat(
        output_frames,
        ignore_index=True
    )


def summarize_backtest_outcomes(outcomes):
    """Summarize historical future price movements."""

    if outcomes is None or outcomes.empty:
        return pd.DataFrame()

    valid = outcomes[
        outcomes["outcome"] != "UNAVAILABLE"
    ].copy()

    if valid.empty:
        return pd.DataFrame()

    summary = (
        valid.groupby(
            [
                "timeframe_minutes",
                "horizon_minutes"
            ]
        )
        .agg(
            observations=("outcome", "count"),
            up_count=(
                "outcome",
                lambda x: (x == "UP").sum()
            ),
            down_count=(
                "outcome",
                lambda x: (x == "DOWN").sum()
            ),
            flat_count=(
                "outcome",
                lambda x: (x == "FLAT").sum()
            ),
            average_points=("future_points", "mean"),
            median_points=("future_points", "median")
        )
        .reset_index()
    )

    summary["up_percentage"] = (
        summary["up_count"]
        / summary["observations"]
        * 100
    )

    summary["down_percentage"] = (
        summary["down_count"]
        / summary["observations"]
        * 100
    )

    summary["flat_percentage"] = (
        summary["flat_count"]
        / summary["observations"]
        * 100
    )

    return summary
    

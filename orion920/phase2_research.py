
import numpy as np
import pandas as pd


# ==================================================
# ORION-920 | PHASE 3.1
# MINUTE-AWARE FEATURE ENGINE
# ==================================================

SUPPORTED_INTERVALS = (1, 3, 5)
MARKET_TIMEZONE = "Asia/Kolkata"


def _prepare(df):
    """Validate, normalize and sort OHLCV candle data."""

    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "timestamp", "open", "high",
                "low", "close", "volume"
            ]
        )

    data = df.copy()

    required = [
        "timestamp", "open", "high",
        "low", "close"
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing required candle columns: "
            + ", ".join(missing)
        )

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

    for col in [
        "open", "high", "low",
        "close", "volume"
    ]:
        if col in data.columns:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    if "volume" not in data.columns:
        data["volume"] = np.nan

    data = data.dropna(
        subset=[
            "timestamp", "open", "high",
            "low", "close"
        ]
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

    data.loc[
        data["volume"] < 0,
        "volume"
    ] = np.nan

    data = data.sort_values(
        "timestamp"
    )

    data = data.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    )

    return data.reset_index(drop=True)


def _local_timestamps(timestamp):
    """Convert timestamps to Indian market timezone."""

    if timestamp.dt.tz is None:
        return timestamp.dt.tz_localize(
            MARKET_TIMEZONE
        )

    return timestamp.dt.tz_convert(
        MARKET_TIMEZONE
    )


def _session_dates(timestamp):
    return _local_timestamps(
        timestamp
    ).dt.date


def _infer_interval(data):
    """Infer most common intraday interval."""

    if len(data) < 2:
        return 1

    local = _local_timestamps(
        data["timestamp"]
    )

    differences = (
        local.groupby(local.dt.date)
        .diff()
        .dropna()
    )

    minutes = (
        differences.dt.total_seconds() / 60
    )

    minutes = minutes[minutes > 0]

    if minutes.empty:
        return 1

    mode = minutes.mode()

    if mode.empty:
        return 1

    inferred = int(round(float(mode.iloc[0])))

    if inferred not in SUPPORTED_INTERVALS:
        raise ValueError(
            "Unable to infer supported candle interval."
        )

    return inferred


def _add_segment_id(data, interval_minutes):
    """Prevent rolling calculations across gaps and sessions."""

    local = _local_timestamps(
        data["timestamp"]
    )

    difference = local.diff()

    new_session = (
        local.dt.date != local.dt.date.shift(1)
    )

    broken_interval = (
        difference != pd.Timedelta(
            minutes=interval_minutes
        )
    )

    new_segment = (
        new_session | broken_interval
    )

    if len(new_segment):
        new_segment.iloc[0] = True

    return new_segment.cumsum()


def _bars_for_minutes(minutes, interval):
    """
    Return exact bar count for a minute lookback.
    Non-divisible windows are not approximated.
    """

    if minutes % interval != 0:
        return None

    return minutes // interval


def _rolling_feature(series, minutes, interval):
    bars = _bars_for_minutes(
        minutes,
        interval
    )

    if bars is None or bars < 1:
        return pd.Series(
            np.nan,
            index=series.index
        )

    return series.rolling(
        window=bars,
        min_periods=bars
    ).mean()


def add_features(df, interval_minutes=None):
    """
    Calculate minute-aware features.

    Feature names represent actual minute windows.
    A non-divisible window is returned as NaN.

    timestamp:
        Candle start time.

    feature_available_at:
        Candle completion time.
    """

    data = _prepare(df)

    if data.empty:
        return data

    if interval_minutes is None:
        interval_minutes = _infer_interval(data)

    if interval_minutes not in SUPPORTED_INTERVALS:
        raise ValueError(
            "interval_minutes must be 1, 3 or 5."
        )

    data = data.copy()

    local = _local_timestamps(
        data["timestamp"]
    )

    data["feature_available_at"] = (
        local
        + pd.Timedelta(
            minutes=interval_minutes
        )
    )

    data["_session"] = (
        local.dt.date
    )

    data["_segment"] = _add_segment_id(
        data,
        interval_minutes
    )

    grouped_close = data.groupby(
        "_segment"
    )["close"]

    # ------------------------------------------
    # MINUTE-AWARE RETURNS
    # ------------------------------------------

    for minutes in [1, 3, 5]:

        bars = _bars_for_minutes(
            minutes,
            interval_minutes
        )

        column = f"return_{minutes}m"

        if bars is None:
            data[column] = np.nan
        else:
            data[column] = (
                grouped_close.transform(
                    lambda s: s.pct_change(
                        bars,
                        fill_method=None
                    )
                )
            )

    # ------------------------------------------
    # MOMENTUM
    # ------------------------------------------

    for minutes in [5, 15]:

        bars = _bars_for_minutes(
            minutes,
            interval_minutes
        )

        column = f"momentum_{minutes}"

        if bars is None:
            data[column] = np.nan
        else:
            data[column] = (
                grouped_close.transform(
                    lambda s: s - s.shift(bars)
                )
            )

    # ------------------------------------------
    # MINUTE-AWARE SMA
    # ------------------------------------------

    for minutes in [5, 15, 30]:

        bars = _bars_for_minutes(
            minutes,
            interval_minutes
        )

        column = f"sma_{minutes}"

        if bars is None:
            data[column] = np.nan
        else:
            data[column] = (
                grouped_close.transform(
                    lambda s: s.rolling(
                        window=bars,
                        min_periods=bars
                    ).mean()
                )
            )

    # ------------------------------------------
    # LOG RETURNS
    # ------------------------------------------

    data["_log_return"] = (
        data.groupby("_segment")["close"]
        .transform(
            lambda s: np.log(
                s / s.shift(1)
            )
        )
    )

    grouped_log_return = data.groupby(
        "_segment"
    )["_log_return"]

    # ------------------------------------------
    # REALIZED VOLATILITY
    # ------------------------------------------

    for minutes in [5, 15]:

        bars = _bars_for_minutes(
            minutes,
            interval_minutes
        )

        column = f"realized_vol_{minutes}"

        if bars is None or bars < 2:
            data[column] = np.nan
        else:
            data[column] = (
                grouped_log_return.transform(
                    lambda s: (
                        s.rolling(
                            window=bars,
                            min_periods=bars
                        ).std()
                        * np.sqrt(bars)
                    )
                )
            )

    # ------------------------------------------
    # VOLUME FEATURES
    # ------------------------------------------

    valid_volume = data["volume"].where(
        data["volume"] > 0
    )

    data["volume_available"] = (
        valid_volume.notna()
    )

    data["_valid_volume"] = valid_volume

    grouped_volume = data.groupby(
        "_segment"
    )["_valid_volume"]

    volume_mean = grouped_volume.transform(
        lambda s: s.rolling(
            20,
            min_periods=10
        ).mean()
    )

    volume_std = grouped_volume.transform(
        lambda s: s.rolling(
            20,
            min_periods=10
        ).std()
    )

    data["volume_z20"] = (
        (valid_volume - volume_mean)
        / volume_std.replace(0, np.nan)
    )

    # ------------------------------------------
    # SESSION VWAP
    # ------------------------------------------

    typical_price = (
        data["high"]
        + data["low"]
        + data["close"]
    ) / 3

    price_volume = (
        typical_price * valid_volume
    )

    cumulative_pv = (
        price_volume.groupby(
            data["_session"]
        ).cumsum()
    )

    cumulative_volume = (
        valid_volume.groupby(
            data["_session"]
        ).cumsum()
    )

    data["vwap_session"] = (
        cumulative_pv
        / cumulative_volume.where(
            cumulative_volume > 0
        )
    )

    data["vwap_deviation"] = (
        data["close"]
        / data["vwap_session"]
        - 1
    )

    data = data.drop(
        columns=[
            "_session",
            "_segment",
            "_log_return",
            "_valid_volume"
        ],
        errors="ignore"
    )

    return data.reset_index(drop=True)


def resample_candles(df, minutes=3):
    """
    Build complete intraday candles.

    Every expected minute timestamp must exist
    inside each resampled bucket.
    """

    if minutes not in SUPPORTED_INTERVALS:
        raise ValueError(
            "Supported timeframes are 1, 3 and 5 minutes."
        )

    data = _prepare(df)

    if data.empty:
        return data

    if minutes == 1:
        return data

    frames = []

    local = _local_timestamps(
        data["timestamp"]
    )

    data["_session_date"] = local.dt.date

    for session_date, day in data.groupby(
        "_session_date",
        sort=True
    ):

        day = day.drop(
            columns=["_session_date"]
        ).set_index("timestamp")

        args = {
            "rule": f"{minutes}min",
            "origin": "start_day",
            "offset": "15min",
            "label": "left",
            "closed": "left"
        }

        result = day.resample(
            **args
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": lambda s: s.sum(
                min_count=1
            )
        })

        complete_labels = []

        for label in result.index:

            expected = pd.date_range(
                start=label,
                periods=minutes,
                freq="1min"
            )

            actual = day.index[
                day.index.isin(expected)
            ]

            if (
                len(actual) == minutes
                and actual.equals(expected)
            ):
                complete_labels.append(label)

        result = result.loc[
            result.index.isin(complete_labels)
        ].copy()

        if not result.empty:
            frames.append(
                result.reset_index()
            )

    if not frames:
        return pd.DataFrame()

    output = pd.concat(
        frames,
        ignore_index=True
    )

    return _prepare(output)


def opening_snapshot(day_data):
    """Validate exactly five opening 1-minute candles."""

    data = _prepare(day_data)

    if data.empty:
        return {
            "status": "No opening data available"
        }

    local = _local_timestamps(
        data["timestamp"]
    )

    trading_date = local.dt.date.max()

    data = data.loc[
        local.dt.date == trading_date
    ].copy()

    data = data.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    first_timestamp = pd.Timestamp(
        f"{trading_date} 09:15:00",
        tz=MARKET_TIMEZONE
    )

    expected = pd.date_range(
        start=first_timestamp,
        periods=5,
        freq="1min"
    )

    local_data = _local_timestamps(
        data["timestamp"]
    )

    opening = data.loc[
        local_data.isin(expected)
    ].copy()

    actual = list(
        _local_timestamps(
            opening["timestamp"]
        )
    )

    complete = (
        len(actual) == 5
        and actual == list(expected)
    )

    if not complete:
        return {
            "status": "Incomplete opening data",
            "candles_found": len(opening),
            "candles_required": 5,
            "missing_timestamps": [
                str(ts)
                for ts in expected
                if ts not in actual
            ]
        }

    first = opening.iloc[0]
    last = opening.iloc[-1]

    volume_values = opening["volume"]

    has_volume = (
        volume_values.notna().all()
        and (volume_values > 0).all()
    )

    return {
        "status": "Available",
        "candles": 5,
        "open": round(float(first["open"]), 2),
        "high": round(float(opening["high"].max()), 2),
        "low": round(float(opening["low"].min()), 2),
        "last_close": round(float(last["close"]), 2),
        "opening_range": round(
            float(
                opening["high"].max()
                - opening["low"].min()
            ),
            2
        ),
        "net_change": round(
            float(last["close"] - first["open"]),
            2
        ),
        "volume": (
            float(volume_values.sum())
            if has_volume else None
        ),
        "volume_status": (
            "Available"
            if has_volume
            else "Unavailable for this instrument"
        )
        }
    

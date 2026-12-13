
import numpy as np
import pandas as pd


# ==================================================
# ORION-920 · PHASE 2.3
# Session-safe and gap-aware feature engine
# ==================================================

SUPPORTED_INTERVALS = (1, 3, 5)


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

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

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

    # Remove invalid OHLC rows.
    valid_ohlc = (
        (data["high"] >= data["low"])
        & (data["high"] >= data["open"])
        & (data["high"] >= data["close"])
        & (data["low"] <= data["open"])
        & (data["low"] <= data["close"])
        & (data["open"] > 0)
        & (data["high"] > 0)
        & (data["low"] > 0)
        & (data["close"] > 0)
    )

    data = data.loc[valid_ohlc].copy()

    # Negative volume is invalid.
    data.loc[
        data["volume"] < 0, "volume"
    ] = np.nan

    data = data.sort_values("timestamp")

    data = data.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    )

    return data.reset_index(drop=True)


def _local_timestamps(timestamp):
    """Convert timestamps to Asia/Kolkata."""

    if timestamp.dt.tz is None:
        return timestamp.dt.tz_localize(
            "Asia/Kolkata"
        )

    return timestamp.dt.tz_convert(
        "Asia/Kolkata"
    )


def _session_dates(timestamp):
    """Return Indian-market session dates."""

    local = _local_timestamps(timestamp)
    return local.dt.date


def _infer_interval(data):
    """
    Infer the most common candle interval.
    Supported intervals: 1, 3 and 5 minutes.
    """

    if len(data) < 2:
        return 1

    timestamps = data["timestamp"]

    local = _local_timestamps(timestamps)

    differences = (
        local.groupby(local.dt.date)
        .diff()
        .dropna()
    )

    minute_differences = (
        differences.dt.total_seconds() / 60
    )

    minute_differences = minute_differences[
        minute_differences > 0
    ]

    if minute_differences.empty:
        return 1

    mode = minute_differences.mode()

    if mode.empty:
        return 1

    inferred = int(round(float(mode.iloc[0])))

    if inferred not in SUPPORTED_INTERVALS:
        return 1

    return inferred


def _add_segment_id(data, interval_minutes):
    """
    Create a new segment when:
    - Trading date changes
    - A candle is missing
    - Time interval is irregular

    Rolling indicators must not cross segments.
    """

    local = _local_timestamps(data["timestamp"])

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

    if len(new_segment) > 0:
        new_segment.iloc[0] = True

    return new_segment.cumsum()


def add_features(df, interval_minutes=None):
    """
    Calculate session-safe and gap-aware features.

    interval_minutes:
        1 = one-minute candles
        3 = three-minute candles
        5 = five-minute candles

    If omitted, interval is inferred from timestamps.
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

    close = data["close"]

    # --------------------------------------------------
    # SESSION AND CONTINUITY GROUPS
    # --------------------------------------------------

    data["_session"] = _session_dates(
        data["timestamp"]
    )

    data["_segment"] = _add_segment_id(
        data,
        interval_minutes
    )

    grouped_close = data.groupby(
        "_segment"
    )["close"]

    # --------------------------------------------------
    # RETURNS
    # --------------------------------------------------

    data["return_1m"] = grouped_close.transform(
        lambda s: s.pct_change(
            1,
            fill_method=None
        )
    )

    data["return_3m"] = grouped_close.transform(
        lambda s: s.pct_change(
            3,
            fill_method=None
        )
    )

    data["return_5m"] = grouped_close.transform(
        lambda s: s.pct_change(
            5,
            fill_method=None
        )
    )

    # --------------------------------------------------
    # MOMENTUM
    # --------------------------------------------------

    data["momentum_5"] = grouped_close.transform(
        lambda s: s - s.shift(5)
    )

    data["momentum_15"] = grouped_close.transform(
        lambda s: s - s.shift(15)
    )

    # --------------------------------------------------
    # MOVING AVERAGES
    # --------------------------------------------------

    for period in [5, 15, 30]:

        data[f"sma_{period}"] = (
            grouped_close.transform(
                lambda s: s.rolling(
                    window=period,
                    min_periods=period
                ).mean()
            )
        )

    # --------------------------------------------------
    # LOG RETURNS
    # --------------------------------------------------

    data["_log_return"] = data.groupby(
        "_segment"
    )["close"].transform(
        lambda s: np.log(
            s / s.shift(1)
        )
    )

    # --------------------------------------------------
    # REALIZED VOLATILITY
    # --------------------------------------------------

    grouped_log_return = data.groupby(
        "_segment"
    )["_log_return"]

    data["realized_vol_5"] = (
        grouped_log_return.transform(
            lambda s: (
                s.rolling(
                    5,
                    min_periods=5
                ).std() * np.sqrt(5)
            )
        )
    )

    data["realized_vol_15"] = (
        grouped_log_return.transform(
            lambda s: (
                s.rolling(
                    15,
                    min_periods=15
                ).std() * np.sqrt(15)
            )
        )
    )

    # --------------------------------------------------
    # VOLUME FEATURES
    # --------------------------------------------------

    volume = data["volume"]

    valid_volume = volume.where(
        volume > 0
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

    # --------------------------------------------------
    # SESSION VWAP
    # --------------------------------------------------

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

    # --------------------------------------------------
    # CLEAN INTERNAL COLUMNS
    # --------------------------------------------------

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
    Convert 1-minute candles into complete
    1, 3 or 5-minute candles.

    Incomplete buckets are excluded.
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

    data = data.set_index("timestamp")

    rule = f"{minutes}min"

    resample_args = {
        "rule": rule,
        "origin": "start_day",
        "offset": "15min",
        "label": "left",
        "closed": "left"
    }

    # --------------------------------------------------
    # OHLC AGGREGATION
    # --------------------------------------------------

    result = data.resample(
        **resample_args
    ).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": lambda s: s.sum(
            min_count=1
        )
    })

    # --------------------------------------------------
    # COMPLETE BUCKET VALIDATION
    # --------------------------------------------------

    counts = (
        data["close"]
        .resample(**resample_args)
        .count()
    )

    result = result.loc[
        counts == minutes
    ].copy()

    result = result.dropna(
        subset=[
            "open", "high",
            "low", "close"
        ]
    )

    result = result.reset_index()

    return _prepare(result)


def opening_snapshot(day_data):
    """
    Validate and summarize exactly five opening candles:
    09:15, 09:16, 09:17, 09:18 and 09:19 IST.
    """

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
        tz="Asia/Kolkata"
    )

    expected_timestamps = pd.date_range(
        start=first_timestamp,
        periods=5,
        freq="1min"
    )

    local_data = _local_timestamps(
        data["timestamp"]
    )

    opening = data.loc[
        local_data.isin(expected_timestamps)
    ].copy()

    opening = opening.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    actual_timestamps = list(
        _local_timestamps(
            opening["timestamp"]
        )
    )

    expected_list = list(
        expected_timestamps
    )

    complete = (
        len(actual_timestamps) == 5
        and actual_timestamps == expected_list
    )

    if not complete:

        return {
            "status": "Incomplete opening data",
            "candles_found": int(len(opening)),
            "candles_required": 5,
            "missing_timestamps": [
                str(ts)
                for ts in expected_timestamps
                if ts not in actual_timestamps
            ]
        }

    first = opening.iloc[0]
    last = opening.iloc[-1]

    volume_values = opening["volume"]

    has_volume = (
        volume_values.notna().all()
        and (volume_values > 0).all()
    )

    total_volume = (
        float(volume_values.sum())
        if has_volume
        else None
    )

    return {
        "status": "Available",
        "candles": 5,
        "open": round(
            float(first["open"]), 2
        ),
        "high": round(
            float(opening["high"].max()), 2
        ),
        "low": round(
            float(opening["low"].min()), 2
        ),
        "last_close": round(
            float(last["close"]), 2
        ),
        "opening_range": round(
            float(
                opening["high"].max()
                - opening["low"].min()
            ),
            2
        ),
        "net_change": round(
            float(
                last["close"]
                - first["open"]
            ),
            2
        ),
        "volume": total_volume,
        "volume_status": (
            "Available"
            if has_volume
            else "Unavailable for this instrument"
        )
    }
    


from __future__ import annotations

import pandas as pd

# =====================================================
# ORION-920 | PHASE 2.3
# Historical Data Integrity & Backtest Preparation
# =====================================================

MARKET_TIMEZONE = "Asia/Kolkata"

SESSION_START = "09:15"
SESSION_END = "15:29"

EXPECTED_CANDLES = 375

REQUIRED_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
]


def _prepare_integrity_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize historical candle data.
    Naive timestamps are assumed to be Indian market time.
    """

    if df is None or df.empty:
        return pd.DataFrame(
            columns=REQUIRED_COLUMNS + ["date", "time"]
        )

    data = df.copy()

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert timestamps
    timestamps = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize(
            MARKET_TIMEZONE,
            ambiguous="NaT",
            nonexistent="NaT"
        )
    else:
        timestamps = timestamps.dt.tz_convert(
            MARKET_TIMEZONE
        )

    data["timestamp"] = timestamps

    # Convert OHLC values to numeric
    for col in ["open", "high", "low", "close"]:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    # Volume is optional
    if "volume" not in data.columns:
        data["volume"] = float("nan")
    else:
        data["volume"] = pd.to_numeric(
            data["volume"],
            errors="coerce"
        )

    # Remove invalid rows
    data = data.dropna(
        subset=REQUIRED_COLUMNS
    )

    # Validate OHLC
    valid_ohlc = (
        (data["high"] >= data["low"])
        & (data["high"] >= data["open"])
        & (data["high"] >= data["close"])
        & (data["low"] <= data["open"])
        & (data["low"] <= data["close"])
        & (data[["open", "high", "low", "close"]] > 0).all(axis=1)
    )

    data = data.loc[valid_ohlc].copy()

    # Sort and remove duplicate timestamps
    data = data.sort_values("timestamp")

    data = data.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    )

    data["date"] = data["timestamp"].dt.date
    data["time"] = data["timestamp"].dt.strftime("%H:%M")

    return data.reset_index(drop=True)


def _expected_session_timestamps(date):
    """
    Generate expected 1-minute timestamps:
    09:15 through 15:29 = 375 candles.
    """

    start = pd.Timestamp(
        f"{date} {SESSION_START}",
        tz=MARKET_TIMEZONE
    )

    return pd.date_range(
        start=start,
        periods=EXPECTED_CANDLES,
        freq="1min"
    )


def prepare_backtest_dataset(df: pd.DataFrame) -> dict:
    """
    Separate complete trading sessions from partial sessions.

    Returns:
        backtest_data
        partial_data
        session_summary
        counts
    """

    data = _prepare_integrity_data(df)

    if data.empty:
        empty = pd.DataFrame()

        return {
            "backtest_data": empty,
            "partial_data": empty,
            "session_summary": empty,
            "counts": {
                "total_rows": 0,
                "complete_sessions": 0,
                "partial_sessions": 0,
                "complete_rows": 0,
                "partial_rows": 0,
            },
        }

    # Keep regular market hours on weekdays
    weekday_data = data[
        (data["timestamp"].dt.dayofweek < 5)
        & (data["time"] >= SESSION_START)
        & (data["time"] <= SESSION_END)
    ].copy()

    complete_frames = []
    partial_frames = []
    summaries = []

    # Check each date independently
    for session_date, day_data in weekday_data.groupby(
        "date",
        sort=True
    ):

        expected = _expected_session_timestamps(
            session_date
        )

        actual = pd.DatetimeIndex(
            day_data["timestamp"].sort_values()
        )

        missing = expected.difference(actual)

        extra = actual.difference(expected)

        candle_count = len(actual)

        is_complete = (
            candle_count == EXPECTED_CANDLES
            and len(missing) == 0
            and len(extra) == 0
        )

        if is_complete:
            status = "COMPLETE"
            complete_frames.append(day_data)
        else:
            status = "PARTIAL"
            partial_frames.append(day_data)

        summaries.append({
            "date": str(session_date),
            "status": status,
            "candles_found": candle_count,
            "expected_candles": EXPECTED_CANDLES,
            "missing_candles": len(missing),
            "extra_candles": len(extra),
            "first_candle": (
                actual.min().strftime("%H:%M")
                if len(actual) else None
            ),
            "last_candle": (
                actual.max().strftime("%H:%M")
                if len(actual) else None
            ),
        })

    # Combine complete and partial sessions
    backtest_data = (
        pd.concat(complete_frames, ignore_index=True)
        if complete_frames
        else weekday_data.iloc[0:0].copy()
    )

    partial_data = (
        pd.concat(partial_frames, ignore_index=True)
        if partial_frames
        else weekday_data.iloc[0:0].copy()
    )

    session_summary = pd.DataFrame(summaries)

    counts = {
        "total_rows": len(weekday_data),
        "complete_sessions": len(complete_frames),
        "partial_sessions": len(partial_frames),
        "complete_rows": len(backtest_data),
        "partial_rows": len(partial_data),
    }

    return {
        "backtest_data": backtest_data,
        "partial_data": partial_data,
        "session_summary": session_summary,
        "counts": counts,
    }
  
